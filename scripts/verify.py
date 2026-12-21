"""Run both production CLIs with no shared interpreter state or archive access."""

import os, sys, tempfile, subprocess, traceback, time, shutil, csv, hashlib, json, platform, importlib.metadata as meta
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.kbat.common import check, read, write, sha, lines, digest, commit
from src.kbat.handoff import WEIGHT, CONFIG

OUT = (
    ROOT / "runs/integration" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
)
OUT.mkdir(parents=True, exist_ok=False)
CLI = ROOT / "scripts/kbat.py"
D = dict(
    status="INCOMPLETE",
    GPU_RUNTIME="NOT_RUN",
    gpu_requests=0,
    commands=[],
    negatives={},
    handoff={},
    isolation={},
    directory=str(OUT),
)


class Incomplete(Exception):
    pass


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args], text=True).strip()


def run(name, *args, script=CLI, expected=None):
    print("CPU", name, flush=True)
    trace = OUT / (name + ".audit.json")
    command = [
        sys.executable,
        "-IB",
        str(ROOT / "scripts/isolated.py"),
        str(trace),
        str(script),
        *map(str, args),
    ]
    env = {
        k: os.environ[k]
        for k in (
            "PATH",
            "HOME",
            "LANG",
            "LC_ALL",
            "CUDA_VISIBLE_DEVICES",
            "NVIDIA_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "HF_HUB_OFFLINE",
            "HF_DATASETS_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "TOKENIZERS_PARALLELISM",
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
        )
        if k in os.environ
    }
    with tempfile.TemporaryDirectory(prefix="kbat-cpu-", dir="/tmp") as cwd:
        start = time.monotonic()
        p = subprocess.run(command, cwd=cwd, env=env, capture_output=True)
    log = OUT / (name + ".stdout")
    log.write_bytes(p.stdout)
    (OUT / (name + ".stderr")).write_bytes(p.stderr)
    record = dict(
        name=name,
        cmd=command,
        cwd=cwd,
        exit=p.returncode,
        stdout_sha=sha(log),
        stderr_sha=digest(p.stderr),
        seconds=round(time.monotonic() - start, 3),
    )
    D["commands"].append(record)
    err = p.stderr.decode(errors="replace")
    if not trace.exists():
        raise Incomplete("missing isolation trace " + err[-500:])
    audit = read(trace)
    record["audit_sha"] = sha(trace)
    check(
        audit["cuda"] == ""
        and audit["network"] == "seccomp"
        and not audit["denied"]
        and "vllm" not in audit["modules"],
        "isolation " + str(audit["denied"][:3]),
    )
    check(
        all(
            Path(v).is_relative_to(ROOT)
            for k, v in audit["modules"].items()
            if k.startswith("src.")
        ),
        "module outside project",
    )
    paths = [
        str(Path(f).relative_to(ROOT))
        for f in audit["files"]
        if f.startswith(str(ROOT / "data") + "/")
    ]
    D["isolation"][name] = dict(
        opened_data=paths,
        denied=audit["denied"],
        network=audit["network"],
        modules=audit["modules"],
    )
    if expected:
        D["negatives"][name] = dict(
            expected=expected, actual=err.strip()[-300:], exit=p.returncode
        )
        check(
            p.returncode == 2 and "KBAT: " + expected in err and "Traceback" not in err,
            "unexpected rejection " + name + " " + err[-500:],
        )
        return
    if p.returncode:
        if "No such file" in err or "ModuleNotFoundError" in err:
            raise Incomplete(err[-600:])
        raise RuntimeError(name + " " + err[-900:])
    data = json.loads(p.stdout)
    check(data.get("gpu_requests", 0) == 0, "GPU request")
    return data


def evaluate(name, paths, **kwargs):
    args = ["eval", "--models", *paths, "--evidence-dir", OUT / "eval", "--run", name]
    for key, value in kwargs.items():
        args.extend(["--" + key, *(value if isinstance(value, list) else [value])])
    return run(name, *args)


def compare_file(key, path, exported, model, expected, adapter):
    actual = sha(path)
    check(actual == exported["manifest_sha"] == model["manifest_sha"], "manifest bytes")
    check(
        model["base"] == read(ROOT / "configs/base.json")
        and model["base_path"] == read(ROOT / "models/location.json")["snapshot"],
        "loaded base",
    )
    check(
        model["kind"] == ("lora" if adapter else "base")
        and model["adapter_path"] == (str(adapter) if adapter else None),
        "backend target",
    )
    check(all(model[k] == v for k, v in expected.items()), "independent model identity")
    files = {k: sha(adapter / k) for k in (WEIGHT, CONFIG)} if adapter else None
    fp = hashlib.sha256(
        json.dumps(
            {"base": model["base"], "adapter": files},
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    ).hexdigest()
    check(
        fp == model["weight_id"] == exported["weight_id"] and files == model["files"],
        "weight binding",
    )
    D["handoff"][key] = dict(
        export_sha=exported["manifest_sha"],
        read_sha=model["manifest_sha"],
        weight_id=fp,
        match=True,
        adapter_files=files,
        manifest=str(path),
        adapter=model["adapter_path"],
        method=model["method_id"],
        steps=model["steps"],
    )


def proof(result):
    bank = ROOT / "cache/eval/formal/v1"
    dest = Path(result["directory"])
    slots = next(dest.glob("slots-*.jsonl"))
    expected = {
        (x["arm"], x["id"], x["draw"]): x for x in lines(bank / "ratings.jsonl")
    }
    check(len(expected) == 63360, "ratings count")
    decisions = {i: x for i, x in lines(bank / "adjudication.jsonl")}
    mapping = read(ROOT / "models/formal400/mapping.json")
    reviews = 0
    unknown = {}
    original = {
        (r["arm"], r["id"], r["draw"]): r for r in lines(bank / "original.jsonl")
    }
    check(len(original) == 63360, "original count")
    sequence = list(lines(bank / "mapping.jsonl"))
    for idx, s in enumerate(lines(slots)):
        ref = sequence[idx % len(sequence)]
        check(
            all(s[k] == ref[k] for k in ("id", "draw", "bench")),
            "historical slot order",
        )
        raw = original.pop((s["model"], s["id"], s["draw"]))
        a = s["model"]
        z = expected.pop((a, s["id"], s["draw"]))
        check(
            z["model_key"] == mapping[a]["model_key"] == raw["model_key"]
            and raw["sha"] == z["sha"]
            and raw["key"] == z["key"],
            "sealed answer",
        )
        check(
            raw["correct"] == s["raw_correct"] == z["raw_correct"]
            and s["state"] == "hit"
            and z["review_sha"] == s["review"],
            "raw score",
        )
        for k in ("bench", "seed", "finish", "tokens", "eos", "parsed", "correct"):
            check(s[k] == z[k], "slot mismatch " + k)
        grade = raw["correct"]
        parsed = raw["parsed"]
        if z["review_sha"]:
            reviews += 1
            decision = decisions[z["ticket"]]["decision"]
            if z["bench"] == "Verified400":
                grade = {
                    "wrong": False,
                    "no_delivery": False,
                    "correct": True,
                    "unclear": None,
                }[decision]
                parsed = decision in ["wrong", "correct"]
            else:
                check(decision == "as_scored", "external review")
        check(grade == s["correct"] and parsed == s["parsed"], "adjudication mismatch")
        if grade is None:
            unknown[z["bench"]] = unknown.get(z["bench"], 0) + 1
    check(not expected and unknown == {"Verified400": 9, "Omni": 4}, "unknown scores")
    contributions = read(dest / "contributions.json")
    count = 0
    for z in csv.DictReader((bank / "question_scores.csv").open()):
        if z["subset"] != "main":
            continue
        v = contributions[z["bench"]][z["id"]][z["arm"]]
        for k in (
            "s",
            "u",
            "avg",
            "coverage",
            "strict",
            "parsed",
            "truncated",
            "length",
        ):
            if z[k]:
                check(abs(float(z[k]) - v[k]) < 1e-10, "question " + k)
        count += 1
    check(count == 6180, "question count")
    checked = 0
    for z in csv.DictReader((bank / "method_scores.csv").open()):
        if z["subset"] != "main":
            continue
        v = result["benchmarks"][z["bench"]]["arms"][z["arm"]]
        for k in (
            "correct",
            "n",
            "avg",
            "coverage",
            "strict",
            "parsed",
            "truncated",
            "length",
        ):
            check(abs(float(z[k]) - v[k]) < 1e-9, "historical metric " + k)
        checked += 1
    check(checked == 15, "benchmark coverage")
    return dict(
        slots=63360,
        slots_sha=sha(slots),
        reviews=reviews,
        unknown=unknown,
        question_rows=count,
        metrics=checked,
        report=str(dest / "report.md"),
        report_sha=sha(dest / "report.md"),
    )


def synthetic():
    from src.kbat.evaluation.cache import Cache
    from src.kbat.evaluation.protocol import (
        config,
        roster,
        requests,
        generation,
        score_key,
    )

    ns = OUT / "simulation"
    model = ns / "new"
    name = "cpu/" + OUT.name
    exported = run("tiny", "tiny", "--out", model, "--name", name)
    path = model / "model.json"
    cfg = config("formal400")
    r = roster("Verified400")[0]
    cache = Cache(ns)

    def fill(m):
        keys = []
        for j, x in enumerate(requests(r, cfg)):
            k = generation(m, x)
            keys.append(k)
            y = dict(token_ids=[j + 1, 151645], text="synthetic", finish_reason="stop")
            check(cache.claim(k, "sim"), "claim")
            cache.finish(k, "sim", y, 4096)
            import orjson

            cache.put_score(
                score_key(k, digest(orjson.dumps(y)), r, cfg),
                dict(correct=False, status="unequal", parsed=True),
            )
        return keys

    base = read(ROOT / "configs/baselines.json")["B1"]
    fill(base)
    first = evaluate("new-checkpoint", [path], sandbox=ns)
    m = first["models"][0]
    fp = m["weight_id"]
    compare_file(
        "tiny",
        path,
        exported,
        m,
        dict(
            method_id=name,
            steps=1,
            run_id="new",
            source="synthetic-cpu",
            config_sha=digest(dict(seed=42, lr=0.001)),
        ),
        model,
    )
    check(first["counts"][fp]["missing"] == 16, "synthetic cross-hit")
    keys = fill(m)
    moved = ns / "relocated"
    shutil.copytree(model, moved)
    ref = moved / "model.json"
    write(ref, read(ref) | dict(display="B1"))
    complete = evaluate("moved-display", [ref], sandbox=ns)
    check(complete["counts"][fp]["hit"] == 16 and sha(ref) != sha(path), "renamed hit")
    with cache.transaction() as db:
        db.execute("delete from generation where key=?", (keys[0],))
    partial = evaluate("partial", [path], sandbox=ns)
    check(
        partial["counts"][fp]["missing"] == 1 and partial["counts"][fp]["hit"] == 15,
        "partial hit",
    )
    D["simulation"] = dict(
        initial=first["counts"], complete=complete["counts"], partial=partial["counts"]
    )
    D["negatives"]["moved-display"] = dict(
        expected=16, actual=complete["counts"][fp]["hit"], exit=0
    )
    cache.close()


def historical():
    base = ROOT / "models/formal400"
    refs = OUT / "exports"
    exported = run("export", "export", "--out", refs)
    arms = ["B0", "B1", "B2"]
    paths = [refs / (a + ".json") for a in arms]
    hist = evaluate("formal400", paths, expect=arms, mode="verify")
    mapping = read(base / "mapping.json")
    for a, p, m in zip(arms, paths, hist["models"], strict=True):
        v = mapping[a]
        compare_file(
            a,
            p,
            exported[a],
            m,
            {k: v[k] for k in ("files", "config_sha", "steps", "weight_id")},
            base / a if a != "B0" else None,
        )
        if a != "B0":
            shards = {
                k: h
                for k, h in m["base"]["files"].items()
                if k.endswith(".safetensors")
            }
            check(
                digest(dict(base=shards, adapter=v["files"]))
                == v["model_key"]
                == read(base / a / "receipt.json")["sha256"],
                "historical loader identity",
            )
        z = hist["counts"][a]
        check(
            z["requests"] == z["hit"] == 21120
            and not any(
                z[k] for k in ["missing", "inflight", "conflict", "score_only"]
            ),
            "formal gaps",
        )
    check(hist["code"] == D["commit"], "evaluation source commit")
    D["formal"] = hist["counts"]
    D["metrics"] = hist["benchmarks"]
    D["proof"] = proof(hist)
    full = evaluate("full", paths, expect=arms, suite="full")
    for v in full["counts"].values():
        check(
            v["requests"] == v["hit"] == 24320
            and v["external"] == 17920
            and v["pilot_hits"] == 800,
            "extension",
        )
    D["extension"] = dict(
        plan=full["counts"], status="SEALED_CACHE_PLAN", results_recomputed=False
    )
    failures(refs, paths)


def failures(refs, paths):
    b1 = read(paths[1])
    b2 = read(paths[2])

    def bad(name, update, why):
        p = refs / (name + ".json")
        write(p, b1 | update)
        run(name, "eval", "--models", p, expected=why)

    bad(
        "missing-adapter",
        dict(adapter="absent"),
        "missing required file adapter_config.json",
    )
    bad("swapped", dict(adapter=b2["adapter"]), "adapter digest mismatch")
    bad("wrong-step", dict(steps=99), "training provenance mismatch")
    bad("wrong-config", dict(config_sha="a" * 64), "training provenance mismatch")
    bad("schema", dict(schema="kbat.model/100"), "unsupported schema")
    bad(
        "base",
        dict(base=b1["base"] | dict(revision="other")),
        "base/tokenizer/template incompatible",
    )
    run(
        "impersonation",
        "eval",
        "--models",
        paths[2],
        "--expect",
        "B1",
        expected="baseline mismatch",
    )
    p = refs / "same-display.json"
    write(p, b2 | dict(display=b1["display"]))
    result = evaluate("same-display", [p], suite="pilot")
    v = result["counts"][b2["weight_id"]]
    check(v["hit"] == 800 and b2["weight_id"] != b1["weight_id"], "different weights")
    D["negatives"]["same-display"] = dict(
        expected="B2", actual=result["models"][0]["weight_id"], hits=v["hit"], exit=0
    )
    ns = OUT / "one-gap"
    dest = ns / "formal/v1"
    dest.mkdir(parents=True)
    original = ROOT / "cache/eval/formal/v1"
    with (dest / "slots.jsonl").open("wb") as index, (dest / "answers.zst").open(
        "wb"
    ) as pack, (original / "answers.zst").open("rb") as source:
        removed = None
        count = 0
        for z in lines(original / "slots.jsonl"):
            if z["weight"] != b1["weight_id"]:
                continue
            if removed is None:
                removed = z["key"]
                continue
            offset, size = z["span"]
            source.seek(offset)
            z["span"] = [pack.tell(), size]
            pack.write(source.read(size))
            index.write((json.dumps(z) + "\n").encode())
            count += 1
    write(
        dest / "seal.json",
        dict(
            count=count,
            files={k: sha(dest / k) for k in ("answers.zst", "slots.jsonl")},
        ),
    )
    write(ns / "banks.json", {"formal": sha(dest / "seal.json")})
    res = evaluate("one-gap", [paths[1]], sandbox=ns)
    counts = res["counts"][b1["weight_id"]]
    missing = [
        z["key"]
        for z in lines(next(Path(res["directory"]).glob("slots-*.jsonl")))
        if z["state"] == "missing"
    ]
    check(
        missing == [removed] and counts["hit"] == 21119 and counts["missing"] == 1,
        "one-slot gap",
    )
    D["negatives"]["one-gap"] = dict(
        expected=removed, actual=missing, counts=counts, exit=0
    )


def inputs():
    files = {}
    for rel, group in read(ROOT / "configs/private.json").items():
        for k, v in group.items():
            path = ROOT / rel / k
            check(sha(path) == v, "private model seal " + k)
            files[str(path.relative_to(ROOT))] = v
    for folder in ("data/train", "data/benchmarks", "cache/eval"):
        for f in sorted((ROOT / folder).rglob("*")):
            if f.is_file():
                files[str(f.relative_to(ROOT))] = sha(f)
    return files


def execute():
    D.update(
        commit=commit(),
        branch=git("branch", "--show-current"),
        worktree=git("status", "--porcelain"),
        python=sys.executable,
        python_version=platform.python_version(),
        dependencies={
            k: meta.version(k)
            for k in (
                "torch",
                "transformers",
                "tokenizers",
                "peft",
                "safetensors",
                "numpy",
                "zstandard",
                "orjson",
                "vllm",
            )
        },
    )
    if D["worktree"]:
        raise Incomplete("uncommitted files")
    previous = sorted(OUT.parent.glob("*/verification.json"))
    if previous:
        old = read(previous[-1])
        D["previous"] = dict(
            report=str(previous[-1]),
            same_commit=old.get("commit") == commit(),
            reused=False,
        )
    D["scorers"] = {
        "mv080": "0.8.0",
        "mv090": "0.9.0",
        "distribution_sha": read(ROOT / "configs/eval/dependencies.json"),
    }
    D["inputs"] = inputs()
    for name in ("formal", "omni", "math"):
        if not (ROOT / f"cache/eval/{name}/v1/seal.json").is_file():
            raise Incomplete("missing bank " + name)
    D["versions"] = run("versions", "versions")
    D["training"] = run("audit", "audit")
    topology = run(
        "topology",
        "plan",
        "--arm",
        "B1",
        "--delta",
        ROOT / "configs/train/topology.json",
    )
    check(
        topology["hardware"] == {"train_devices": [4, 1], "sample_devices": [4, 1]}
        and not topology["logical"]
        and topology["accumulation"] == 8,
        "topology control",
    )
    for a, n in [("B1", 800), ("B2", 0)]:
        p = run("plan-" + a, "plan", "--arm", a)
        check(
            (p["steps"], p["presentations"], p["online"]) == (100, 800, n),
            "training plan",
        )
        paths = D["isolation"]["plan-" + a]["opened_data"]
        check(
            set(paths)
            == {
                "data/train/verified_zero_400/v1/" + k
                for k in ["manifest.json", "train.jsonl", "order.json", "answers.jsonl"]
            },
            "training file isolation",
        )
        small = run("smoke-" + a, "plan", "--arm", a, "--smoke")
        check(
            small.pop("smoke") == dict(pause=2, end=3)
            and small.pop("smoke_budget")
            == dict(steps=3, presentations=24, online=24 if a == "B1" else 0)
            and small == p,
            "smoke changed training recipe",
        )
        check(
            p["config"] == read(ROOT / f"configs/train/{a}.json"),
            "frozen defaults changed",
        )
    study = run(
        "overrides",
        "plan",
        "--config",
        ROOT / "configs/train/study.json",
        "--global-batch-size",
        "16",
        "--learning-rate",
        "1e-5",
        "--epochs",
        "3",
        "--max-steps",
        "51",
    )
    check(
        study["steps"] == 51
        and study["presentations"] == 816
        and study["online"] == 1632
        and study["accumulation"] == 8
        and study["config"]["lr"] == 1e-5,
        "budget or CLI precedence",
    )
    run(
        "reject-sft-rollout",
        "plan",
        "--arm",
        "B2",
        "--group-size",
        "2",
        expected="rollout, guidance and sampling options require B1",
    )
    run(
        "reject-batch",
        "plan",
        "--global-batch-size",
        "12",
        expected="global_batch_size must divide dataset size exactly",
    )
    run("reject-lr", "plan", "--learning-rate", "nan", expected="learning_rate")
    D["cpu"] = run("cpu", OUT / "cases", script=ROOT / "tests/offline_cases.py")
    check(D["cpu"]["regression"]["smoke_requests"] == 24, "smoke evaluation budget")
    for k in ("seed", "prompt_token_ids", "cap", "scorer_change", "conflict"):
        D["negatives"][k] = D["cpu"]["regression"][k]
    synthetic()
    historical()
    comparison = run(
        "research-report",
        "eval",
        "--initial",
        "--adapter",
        ROOT / "models/formal400/B1",
        "--config",
        ROOT / "configs/eval/study.json",
        "--output-dir",
        OUT / "research",
        "--samples",
        "1",
        "--run",
        "paired",
        "--mode",
        "report",
    )
    check(
        all(x["hit"] == 2000 for x in comparison["counts"].values())
        and len(comparison["counts"]) == 2,
        "research paired cache",
    )
    D["research"] = dict(budget=study["budget"], comparison=comparison["counts"])
    check(
        D["inputs"] == inputs()
        and commit() == D["commit"]
        and not git("status", "--porcelain"),
        "inputs or commit changed",
    )
    D["inputs_sha"] = digest(D["inputs"])
    if previous and old.get("status") == "CPU_PASS":
        D["previous"]["same_inputs"] = old.get("inputs_sha") == D["inputs_sha"]
        D["previous"]["same_formal"] = (
            old.get("formal") == D["formal"] and old.get("metrics") == D["metrics"]
        )
        if D["previous"]["same_commit"] and D["previous"]["same_inputs"]:
            check(D["previous"]["same_formal"], "non-reproducible replay")
    check(
        all(c["exit"] == 0 or c["name"] in D["negatives"] for c in D["commands"]),
        "nonzero exit",
    )
    D["isolation_passed"] = True
    D["status"] = "CPU_PASS"


if __name__ == "__main__":
    os.umask(0o077)
    try:
        execute()
    except Exception as e:
        D["status"] = (
            "INCOMPLETE"
            if isinstance(e, (FileNotFoundError, Incomplete, meta.PackageNotFoundError))
            else "FAIL"
        )
        D["error"] = str(e)
        traceback.print_exc()
    write(OUT / "verification.json", D)
    summary = [
        f"# {D['status']}",
        f"提交 `{D.get('commit')}`。GPU_RUNTIME=NOT_RUN，GPU 请求 {D['gpu_requests']}。",
    ]
    if "proof" in D:
        summary += [
            "原始三臂逐槽复核，合计 "
            + str(D["proof"]["slots"])
            + " 条。未知评分 "
            + str(D["proof"]["unknown"])
            + "。",
            "|基准|共同题|B0|B1|B2|",
            "|---|---|---|---|---|",
        ]
        for b, v in D["metrics"].items():
            z = v["arms"]
            summary.append(
                f"|{b}|{z['B0']['n']}|"
                + "|".join(str(z[k]["correct"]) for k in ["B0", "B1", "B2"])
                + "|"
            )
    if "error" in D:
        summary.append(D["error"])
    if D["status"] == "CPU_PASS":
        summary += [
            "",
            "两臂各 100 步、800 题次。在线计划 800 / 0。新方法和历史清单跨进程校验通过，历史生成缺口与冲突均为零。完整 MATH 套件只核对计划。",
            "所有结果均来自本次 CPU 核验。真实训练、设备加载及分布式恢复仍待获准验证。",
        ]
    write(
        OUT / "摘要.md",
        "\n\n".join(summary[:2]) + "\n\n" + "\n".join(summary[2:]) + "\n",
    )
    print(D["status"], "GPU_RUNTIME=NOT_RUN", OUT / "verification.json", flush=True)
    sys.exit(0 if D["status"] == "CPU_PASS" else 1)
