from pathlib import Path
import os, time, shutil, collections, itertools
from ..common import ROOT, sha, digest, read, check, write, commit, js
from ..handoff import consume, snapshot
from .protocol import CONFIG, SIZES, config, roster, requests, generation, validate
from .cache import Cache
from .metrics import summarize, metrics
from .score import score
from .prefix import prefix


def select(cfg):
    seen = set()
    for v in cfg["views"]:
        for r in roster("MATH500" if v == "pilot" else v):
            if v == "pilot" and not r["pilot"]:
                continue
            if r["id"] not in seen:
                seen.add(r["id"])
                yield r


def smoke_rows():
    # Preserve native prompts, seed order, stopping budgets and score rules.
    return [
        r | {"seeds": r["seeds"][:2]}
        for b in ("Verified400", "Omni", "MATH500")
        for r in roster(b)[:4]
    ]


def batch_score(cache, pending, limit):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(snapshot() / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    for b, group in itertools.groupby(pending, key=lambda v: v[0]["bench"]):
        for chunk in itertools.batched(group, 16):
            items = []
            meta = []
            for r, rec in chunk:
                y = cache.answer(rec)
                text = y["text"]
                eos = rec["eos"]
                t = y["token_ids"]
                if limit:
                    text, eos, _ = prefix(tok, t, limit)
                    t = t[:limit]
                items.append([r["target"], r["problem"], text, eos])
                meta.append(dict(eos=eos, tokens=len(t), truncated=not eos))
            for (row, rec), v, z in zip(chunk, score(b, items), meta, strict=True):
                if b == "Legacy" and not row["eligible"]:
                    v.update(correct=None, status="ungradable_reference")
                cache.put_score(rec["score_key"], v | z)


def check_generation_scope(a, models):
    check(
        a.approval and len(models) == 1 and not a.prefix and bool(a.sandbox) == a.smoke,
        "explicit missing keys required",
    )


def generate(cache, model, jobs, owner):
    from ..devices import reserve, envgpu
    from ..engine import create

    if not jobs:
        return 0
    with reserve(1) as ids:
        os.environ.update(envgpu(ids[0]))
        cfg = jobs[0][1]
        llm, Params, Request = create(
            model["base_path"],
            cfg["engine"]["maxlen"],
            gemma=model.get("baseline", {}).get("model") == "gemma3-4b-it",
        )
        adapter = (
            Request(model["weight_id"], 1, model["adapter_path"])
            if model["adapter_path"]
            else None
        )
        from vllm.sampling_params import RequestOutputKind

        def submit(key, x):
            param = Params(**cfg["decoding"], max_tokens=x["cap"], seed=x["seed"])
            param.output_kind = RequestOutputKind.FINAL_ONLY
            llm.llm_engine.add_request(
                key,
                dict(prompt_token_ids=x["prompt_token_ids"]),
                param,
                lora_request=adapter,
            )

        def receive():
            for out in llm.llm_engine.step():
                check(out.finished and len(out.outputs) == 1, "backend completion")
                y = out.outputs[0]
                yield out.request_id, list(out.prompt_token_ids), dict(
                    token_ids=list(y.token_ids),
                    text=y.text,
                    finish_reason=y.finish_reason,
                    stop_reason=y.stop_reason,
                )

        def loaded():
            check(
                set(llm.llm_engine.list_loras()) == ({1} if adapter else set()),
                "loaded adapter id",
            )
            print(
                js(
                    dict(
                        event="backend_loaded",
                        weight_id=model["weight_id"],
                        files=model["files"],
                        base=model["base"]["revision"],
                        adapter=model["adapter_path"],
                        lora_ids=sorted(llm.llm_engine.list_loras()),
                        device=ids[0],
                    )
                ),
                flush=True,
            )
            if adapter:
                for name, v in model["files"].items():
                    check(
                        sha(Path(model["adapter_path"]) / name) == v,
                        "loaded adapter digest",
                    )

        total = stream(cache, jobs, owner, submit, receive, loaded)
        check(not llm.llm_engine.has_unfinished_requests(), "unfinished requests")
        return total


def stream(cache, jobs, owner, submit, receive, loaded):
    """formal400 stream_eval.schedule with per-slot durable claims and commits."""
    todo = iter(jobs)
    live = {}
    submitted = 0
    checked = False
    while True:
        while len(live) < 32:
            job = next(todo, None)
            if job is None:
                break
            key, cfg, x = job
            if not cache.claim(key, owner):
                continue
            live[key] = x
            submit(key, x)
            submitted += 1
        if not live:
            return submitted
        for key, ids, y in receive():
            if not checked:
                loaded()
                checked = True
            x = live.pop(key)
            check(ids == x["prompt_token_ids"], "backend prompt")
            cache.finish(key, owner, y, x["cap"])


def evaluate(a):
    import tempfile
    from ..train import historical

    if a.action == "versions":
        return _evaluate(a)
    paths = list(a.models or [])
    with tempfile.TemporaryDirectory(prefix="kbat-reference-") as tmp:
        if a.initial:
            p = Path(tmp) / "B0.json"
            historical("B0", p)
            paths.insert(0, p)
        if a.adapter:
            ref = a.adapter / "model.json"
            if not ref.is_file():
                names = {
                    "B1": ROOT / "models/formal400/B1",
                    "B2": ROOT / "models/formal400/B2",
                    "O461": ROOT / "models/opsd461",
                }
                key = next(
                    (k for k, v in names.items() if a.adapter.resolve() == v), None
                )
                check(
                    key,
                    "--adapter requires a KBAT checkpoint directory with model.json or a sealed adapter",
                )
                ref = Path(tmp) / (key + ".json")
                historical(key, ref)
            paths.append(ref)
        a.models = paths
        return _evaluate(a)


def configure(a):
    import math
    from ..options import identifier

    opts = a.options
    if a.benchmarks is not None:
        views = a.benchmarks
        check(
            views
            and all(isinstance(v, str) and (v in SIZES or v == "pilot") for v in views)
            and len(set(views)) == len(views)
            and not {"pilot", "MATH500"} <= set(views),
            "invalid or overlapping benchmark list",
        )
        check(
            "Legacy" not in views or len(views) == 1, "Legacy requires its own engine"
        )
        cfg = config("full") | dict(views=views)
    else:
        cfg = config(a.suite)
    if cfg["views"] == ["Legacy"]:
        cfg["engine"]["maxlen"] = 8192
    for k in ("temperature", "top_p"):
        if k in opts:
            cfg["decoding"][k] = opts[k]
    dec = cfg["decoding"]
    check(
        1e-4 <= dec["temperature"] < math.inf and 0 < dec["top_p"] <= 1,
        "invalid evaluation decoding",
    )
    for k in ("samples", "max_new_tokens", "cache_namespace"):
        if k in opts:
            cfg[k] = opts[k]
    if "cache_namespace" in opts:
        identifier(opts["cache_namespace"])
        check(not a.sandbox and not a.evidence_dir, "choose one isolated cache")
    if "gpu_id" in opts:
        check(
            a.mode in ("plan", "generate", "resume"),
            "gpu_id only applies to plan or generation",
        )
        device = str(opts["gpu_id"])
        check(device.isdigit(), "invalid gpu_id")
        if a.mode in ("generate", "resume"):
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
            check(
                visible == "all" or device in visible.split(","),
                "gpu_id outside CUDA_VISIBLE_DEVICES",
            )
            os.environ["CUDA_VISIBLE_DEVICES"] = device
    return cfg


def configured_rows(cfg):
    for r in select(cfg):
        k = cfg.get("samples", len(r["seeds"]))
        cap = cfg.get("max_new_tokens", r["cap"])
        check(
            1 <= k <= len(r["seeds"]),
            "samples exceeds frozen seed range or is not positive",
        )
        check(
            0 < cap <= r["cap"],
            "max_new_tokens exceeds native budget or is not positive",
        )
        yield r | dict(seeds=r["seeds"][:k], cap=cap)


def _evaluate(a):
    if a.action == "versions":
        return {
            b: dict(count=len(roster(b)), K=k, cap=c, sha=read(CONFIG / "pins.json")[b])
            for b, (n, k, c) in SIZES.items()
        }
    check(a.models and (not a.expect or len(a.expect) == len(a.models)), "model count")
    expected = read(ROOT / "configs/baselines.json")
    models = [
        consume(p, expected[a.expect[j]] if a.expect else None)
        for j, p in enumerate(a.models)
    ]
    labels = a.expect or [m["weight_id"] for m in models]
    check(len(set(m["weight_id"] for m in models)) == len(labels), "duplicate model")
    if a.adapter:
        check(
            models[-1]["adapter_path"] == str(a.adapter.resolve()),
            "adapter directory mismatch",
        )
    cfg = configure(a)
    if a.mode in ("generate", "resume"):
        import importlib.metadata as meta

        check(meta.version("vllm") == cfg["engine"]["vllm"], "engine version")
    if a.smoke:
        check(
            a.suite == "full"
            and a.sandbox
            and not a.evidence_dir
            and not a.prefix
            and a.mode != "register"
            and not (a.sandbox / "banks.json").exists(),
            "smoke requires isolated full suite",
        )
        check(
            all(
                m["weight_id"] == expected["B0"]["weight_id"]
                or (m["source"] == "smoke" and m["steps"] == 3)
                for m in models
            ),
            "smoke requires B0 or a new three-step checkpoint",
        )
        rows = smoke_rows()
        cfg = cfg | {
            "views": ["Verified400", "Omni", "MATH500"],
            "smoke": {"questions": 4, "draws": 2},
        }
    else:
        rows = list(configured_rows(cfg))
    if "question_order" in cfg:
        check(
            digest([r["id"] for r in rows]) == cfg["question_order"],
            "formal question order",
        )
    check(
        not a.prefix or all(r["cap"] == 16384 for r in rows),
        "prefix requires native 16K",
    )
    check(not a.sandbox or a.smoke or a.mode == "plan", "isolated plan only")
    check(
        not any(m["source"] == "synthetic-cpu" for m in models) or a.sandbox,
        "synthetic namespace",
    )
    if a.sandbox and not a.smoke and not (a.sandbox / "banks.json").exists():
        rows = rows[:1]
    if a.limit is not None:
        check(a.mode == "score" and a.limit > 0, "score limit")
    run = a.run or f"cpu-{time.time_ns()}"
    from ..options import output_root, record

    check(
        "output_dir" not in a.options or not (a.sandbox or a.evidence_dir),
        "conflicting output directories",
    )
    dest = (
        a.sandbox / "plans" / run if a.sandbox else output_root(a.options, "eval") / run
    )
    ns = a.sandbox
    if "cache_namespace" in cfg:
        ns = ROOT / "runs/integration/eval-cache" / cfg["cache_namespace"]
        check(
            ns.resolve() == ns and not (ns / "banks.json").exists(),
            "invalid cache namespace",
        )
    check(dest.resolve() == dest.absolute(), "output path alias")
    if a.sandbox:
        check(
            (ROOT / "runs/integration") in a.sandbox.resolve().parents
            and a.sandbox.absolute() == a.sandbox.resolve(),
            "sandbox path",
        )
    if a.evidence_dir:
        check(
            (ROOT / "runs/integration") in a.evidence_dir.resolve().parents
            and a.mode in ("plan", "verify", "report"),
            "offline evidence directory",
        )
        dest = a.evidence_dir / run
    approved = read(a.approval) if a.approval else None
    if a.mode == "resume":
        check(
            read(dest / "config.json") == cfg and read(dest / "models.json") == models,
            "resume mismatch",
        )
    else:
        dest.mkdir(parents=True, exist_ok=False)
        write(dest / "config.json", cfg)
        write(dest / "models.json", models)
        for j, p in enumerate(a.models):
            shutil.copyfile(p, dest / f"reference-{j}.json")
    record(
        dest,
        a,
        dict(
            config=cfg,
            models=models,
            versions={
                v: read(CONFIG / "pins.json")["MATH500" if v == "pilot" else v]
                for v in cfg["views"]
            },
            cache=str(ns or ROOT / "cache/eval"),
            prefix=a.prefix,
            options=a.options,
            recipe=read(
                CONFIG
                / (
                    (
                        a.suite
                        if a.suite in ("formal400", "external", "full")
                        and not a.benchmarks
                        else "full"
                    )
                    + ".json"
                )
            ),
        ),
    )
    cache = Cache(ns)
    try:
        result = dict(
            run=run,
            directory=str(dest),
            run_name=a.options.get("run_name", run),
            cache_namespace=cfg.get("cache_namespace"),
            code=commit(),
            protocol=digest(cfg),
            banks=cache.seals,
            models=models,
            counts={},
            prefix=a.prefix,
            gpu_requests=0,
        )
        group = collections.defaultdict(lambda: collections.defaultdict(dict))
        pending = []
        jobs = []
        with (dest / f"slots-{time.time_ns()}.jsonl").open("w") as audit:
            for label, model in zip(labels, models, strict=True):
                counts = collections.Counter(
                    dict(
                        requests=0,
                        hit=0,
                        missing=0,
                        conflict=0,
                        inflight=0,
                        score_only=0,
                        unknown=0,
                        pilot_hits=0,
                        external=0,
                    )
                )
                reasons = collections.Counter()
                for r in rows:
                    b = r["bench"]
                    i = r["id"]
                    records = []
                    for j, x in enumerate(requests(r, cfg)):
                        key = generation(model, x)
                        status, z = cache.lookup(key, r, cfg, a.prefix)
                        counts["requests"] += 1
                        counts[status] += 1
                        counts["external"] += int(b not in ("Verified400", "Legacy"))
                        counts["pilot_hits"] += int(
                            r.get("pilot", False) and status in ("hit", "score_only")
                        )
                        if status == "missing":
                            jobs.append((key, cfg, x))
                        if status == "score_only":
                            pending.append((r, z))
                        if status == "hit":
                            if "bank" in z:
                                check(
                                    (z["weight"], z["id"], z["draw"], z["seed"])
                                    == (model["weight_id"], i, j, x["seed"]),
                                    "cross-model or slot mismatch",
                                )
                            if z["correct"] is None:
                                counts["unknown"] += 1
                                reasons[b + "/" + z["status"]] += 1
                            if a.mode == "verify" and not a.prefix:
                                y = cache.answer(z)
                                check(
                                    validate(y, r["cap"]) == z["eos"]
                                    and y["finish_reason"] == z["finish"]
                                    and len(y["token_ids"]) == z["tokens"],
                                    "stored termination",
                                )
                        records.append(z if status == "hit" else dict(correct=None))
                        audit.write(
                            js(
                                dict(
                                    model=label,
                                    bench=b,
                                    id=i,
                                    draw=j,
                                    key=key,
                                    seed=x["seed"],
                                    state=status,
                                    **{
                                        k: z[k]
                                        for k in (
                                            "correct",
                                            "raw_correct",
                                            "eos",
                                            "finish",
                                            "parsed",
                                            "tokens",
                                            "review",
                                            "output",
                                        )
                                        if z and k in z
                                    },
                                )
                            )
                            + "\n"
                        )
                    group[b][i][label] = records
                result["counts"][label] = dict(counts, reasons=dict(reasons))
        if len(models) == 1:
            write(
                dest
                / (
                    "missing.json"
                    if a.mode != "resume"
                    else f"missing-before-{time.time_ns()}.json"
                ),
                dict(
                    run=run, weight_id=models[0]["weight_id"], keys=[x[0] for x in jobs]
                ),
            )
        if a.mode in ("report", "verify"):
            result["benchmarks"] = summarize(group, labels)
            write(
                dest / "contributions.json",
                {
                    b: {
                        i: {k: metrics(v) for k, v in arms.items()}
                        for i, arms in data.items()
                    }
                    for b, data in group.items()
                },
            )
            write(dest / "report.md", report(result))
        if a.mode == "score":
            pending = pending[: a.limit]
            batch_score(cache, pending, a.prefix)
            result["rescored"] = len(pending)
        if a.mode == "register":
            check(
                len(models) == 1 and a.run and a.approval and not a.prefix,
                "external scope file required",
            )
            scope = approved
            check(
                scope["run"] == a.run
                and scope["weight_id"] == models[0]["weight_id"]
                and set(scope["keys"]) <= {k for k, _, _ in jobs},
                "external scope mismatch",
            )
            cache.register(scope["keys"], "external/" + run)
            result["registered"] = len(scope["keys"])
        if a.mode in ("generate", "resume"):
            check_generation_scope(a, models)
            check(
                approved["weight_id"] == models[0]["weight_id"]
                and approved["run"] == run,
                "approval scope",
            )
            allowed = set(approved["keys"])
            check(
                allowed and all(isinstance(k, str) and len(k) == 64 for k in allowed),
                "approval keys",
            )
            jobs = [x for x in jobs if x[0] in allowed]
            check(
                set(cache.seals) == (set() if ns else set(read(CONFIG / "banks.json"))),
                "unresolved historical banks",
            )
            if a.smoke:
                check(len(allowed) <= 24 and len(jobs) <= 24, "smoke request cap")
            result["gpu_requests"] = generate(cache, models[0], jobs, run)
        if a.mode == "resume" and (dest / "summary.json").exists():
            shutil.copyfile(
                dest / "summary.json", dest / f"summary-before-{time.time_ns()}.json"
            )
        write(dest / "summary.json", result)
        return result
    finally:
        cache.close()


def report(result):
    text = [
        "# KBAT 离线对比",
        "",
        f"协议 `{result['protocol']}`，前缀预算 {result['prefix'] or '原生'}。共同题按全部模型全 K 可判计算。",
    ]
    for b, data in result["benchmarks"].items():
        text += [
            "",
            "## " + b,
            "",
            "|模型|共同题|正确次数|Avg|Pass|自然 Avg|自然 Pass|可解析|截断|长度|",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for k, v in data["arms"].items():
            text.append(
                "|"
                + k
                + "|"
                + "|".join(
                    f"{v[x]:.6g}" if x in v else "—"
                    for x in [
                        "n",
                        "correct",
                        "avg",
                        "coverage",
                        "strict",
                        "natural_pass",
                        "parsed",
                        "truncated",
                        "length",
                    ]
                )
                + "|"
            )
        for k, v in data["pairs"].items():
            text.append(
                f"\n{k} 两两完整题 {v['n']}，Avg 差 {v['delta']['avg']:.6f}，配对 95% CI {v['ci95']['avg']}。"
            )
    return "\n".join(text) + "\n"
