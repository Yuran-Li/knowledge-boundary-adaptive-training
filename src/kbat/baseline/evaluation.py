"""Compile the same requests for offline lookup and explicitly approved dispatch."""

from collections import Counter, defaultdict
import csv, orjson
from ..common import check, read, digest, lines
from ..evaluation.protocol import generation, score_key
from .core import cfg, asset, table, profile, tokenizer, encode, Q, G
from .models import consume
from .stats import aggregate


def compile_inputs(model):
    tok = tokenizer(model)
    qs = read(asset("level2/questions.json"))
    members = read(asset("level2/eligible_ids.json"))
    prompts = read(asset(model + "/evidence/eval_prompts.json")) if model == G else {}
    pilot = {(r["id"], r["draw"]): r for r in lines(asset(model + "/whitelist.jsonl"))}
    check(len(pilot) == 1480 and len({u for u, _ in pilot}) == 660, "pilot")
    c = cfg(model)["eval"]
    proto = digest([c["engine"], c["decoding"], *profile(model)[1:]])
    inputs = {}
    order = defaultdict(list)
    for r in lines(asset("level2/roster.jsonl")):
        u, b = r["id"], r["bench"]
        order[b].append(u)
        ids = encode(tok, model, qs[u], True)
        check(
            (
                ids == r["prompt"]
                if model == Q
                else ids[0] == 2 and (u not in prompts or ids == prompts[u])
            )
            and len(ids) + 8192 <= c["engine"]["maxlen"],
            "external prompt " + b,
        )
        check(
            len(set(r["seeds"])) == len(r["seeds"]) == 8 and r["cap"] == 8192,
            "seed table",
        )
        for j, seed in enumerate(r["seeds"]):
            x = dict(
                prompt_token_ids=ids,
                seed=seed,
                cap=8192,
                slot=digest([u, j]),
                protocol=proto,
            )
            if (u, j) in pilot:
                v = pilot[u, j]
                check(
                    (b, seed, x["slot"], digest(x), digest(ids), r["original"])
                    == (
                        v["bench"],
                        v["seed"],
                        v["slot"],
                        v["request_sha"],
                        v["prompt_sha"],
                        v["original"],
                    ),
                    "pilot binding",
                )
            inputs[u, j] = (b, r["original"], x)
    check(
        len(inputs) == 24048
        and pilot.keys() <= inputs.keys()
        and all(sorted(ids) == sorted(members[b]) for b, ids in order.items()),
        "eligible ID",
    )
    for name in ("level1", "level2"):
        use = pilot if name == "level1" else inputs
        counts = Counter((inputs[u, j][0], u) for u, j in use)
        for b, (n, k) in cfg(name)["benchmarks"].items():
            check(
                [v for (bench, _), v in counts.items() if bench == b] == [k] * n,
                "suite shape",
            )
    return inputs, pilot


def view_key(r):
    return digest(
        [
            r["key"],
            r["output"],
            r["ids_sha"],
            r["budget"],
            r["tokens"],
            r["eos"],
            r.get("held"),
            r.get("visible"),
        ]
    )


def score_identity(view, target, rule):
    return digest([view, digest(target), rule])


def cached(model, suite, arms, pilot):
    if not arms:
        return {}

    def parse(r):
        for k in ("seed", "draw", "budget", "tokens"):
            r[k] = int(r[k])
        for k in ("correct", "eos", "parsed"):
            r[k] = {"True": True, "False": False, "": None}[r[k]]
        r["truncated"] = not r["eos"]
        return r

    l1 = {
        (r["arm"], r["id"], r["draw"], r["budget"]): r
        for r in map(parse, table(model + "/eval_slot_ledger.csv"))
        if r["arm"] in arms
    }
    check(len(l1) == 2960 * len(arms), "pilot ledger")
    if model == G or suite == "level1":
        return l1
    rows = {}
    with asset("level2/slot_scores.jsonl").open("rb") as f:
        for line in f:
            r = orjson.loads(line)
            if r["arm"] not in arms:
                continue
            index = r["arm"], r["id"], r["draw"], r["budget"]
            check(index not in rows, "duplicate view")
            if index[1:3] in pilot:
                check(all(r[k] == v for k, v in l1[index].items()), "pilot drift")
            rows[index] = r
    check(len(rows) == 48096 * len(arms), "full ledger")
    return rows


def historical_plan(arms):
    with asset("level2/slot_plan.csv").open() as f:
        for r in csv.DictReader(f):
            if r["arm"] in arms:
                yield r


def arm_name(doc):
    b = doc["baseline"]
    info = cfg(b["model"])
    return (
        info["initial_name"] if b["method"] == "initial" else info["arms"][b["method"]]
    )


def lookup(requests, records, rule):
    missing = []
    scores = []
    rows = []
    for key in requests:
        pair = records.get(key)
        if pair is None:
            missing.append(key)
            continue
        for cap in (4096, 8192):
            if cap not in pair or pair[cap]["rule"] != rule:
                scores.append((key, cap))
            else:
                rows.append(pair[cap]["row"])
    return missing, scores, rows


def evaluate(paths, name, mode, authorization=None):
    docs = [consume(p) for p in paths]
    model = docs[0]["baseline"]["model"]
    check(all(d["baseline"]["model"] == model for d in docs), "mixed bases")
    arms = {arm_name(doc): doc for doc in docs}
    check(len(arms) == len(docs), "duplicate arm")
    known = {a for a, d in arms.items() if d["baseline"]["original"]}
    spec = cfg(name)
    inputs, pilot = compile_inputs(model)
    targets = read(asset("level2/targets.json"))
    data = cached(model, name, known, pilot)
    from .live import Live

    live = Live(model)
    full = model == Q and name == "level2"
    approved = iter(historical_plan(known)) if full else iter(())
    # L2 slot_plan is in the original per-question, draw, then arm order.
    order = [cfg(model)["initial_name"]] + [
        cfg(model)["arms"][k] for k in ("m1", "m1-f", "grpo")
    ]
    old_bench = cfg("level1")["benchmarks"]
    rules = cfg("data.lock")["scorers"]
    reports = {
        a: dict(
            hits=0,
            missing=[],
            score_gaps=[],
            native_caps=Counter(),
            weight_id=d["weight_id"],
        )
        for a, d in arms.items()
    }
    found = []
    rowkeys = set()
    todo = []
    for (u, j), (bench, original, x) in inputs.items():
        pil = (u, j) in pilot
        if not pil and name == "level1":
            continue
        rule = spec["scorers"][bench]
        for a in order:
            if a not in arms:
                continue
            d = arms[a]
            report = reports[a]
            native = (
                16384
                if model == Q and d["kind"] == "base" and bench in old_bench
                else 8192
            )
            req = x if native == 8192 else x | dict(cap=native)
            key = generation(d, req)
            if full and a in known:
                r = next(approved)
                check(
                    (
                        a,
                        u,
                        original,
                        j,
                        bench,
                        req["slot"],
                        key,
                        d["weight_id"],
                        digest(req),
                        digest(req["prompt_token_ids"]),
                        digest(targets[u]),
                        native,
                        int(pil),
                    )
                    == (
                        r["arm"],
                        r["id"],
                        r["original"],
                        int(r["draw"]),
                        r["bench"],
                        r["slot"],
                        r["key"],
                        r["weight"],
                        r["request_sha"],
                        r["prompt_sha"],
                        r["target_sha"],
                        int(r["native_cap"]),
                        int(r["pilot"]),
                    ),
                    "generation binding",
                )
            check(key not in rowkeys, "generation collision")
            rowkeys.add(key)
            pair = {}
            for cap in spec["budgets"]:
                r = data.pop((a, u, j, cap), None)
                if not r:
                    continue
                check(
                    (r["bench"], r["key"], r["seed"]) == (bench, key, x["seed"])
                    and r["output"]
                    and r["score_key"]
                    and r["ids_sha"]
                    and 0 < r["tokens"] <= cap
                    and (r["eos"] or r["tokens"] == cap),
                    "sealed score identity " + a + " " + bench,
                )
                if bench in ("Omni", "MATH500"):
                    check(
                        r["score_key"]
                        == score_key(
                            key,
                            r["output"],
                            dict(bench=bench, target=targets[u]),
                            dict(scorers=rules),
                            cap,
                        ),
                        "boxed scoring key",
                    )
                elif bench in ("MinervaMath", "OlympiadBench"):
                    check(
                        r["score_key"]
                        == digest([key, r["output"], r["visible"], cap, rules[bench]]),
                        "local scoring key",
                    )
                pair[cap] = dict(
                    row=r,
                    rule=rules[bench],
                    identity=score_identity(view_key(r), targets[u], rules[bench]),
                )
            if pair:
                check(
                    key not in live.cache.live,
                    "sealed generation conflicts with local cache",
                )
                check(
                    len({p["row"]["output"] for p in pair.values()}) == 1,
                    "prefix source",
                )
            else:
                pair = live.existing(key, u, targets[u], rule)
            missing, gaps, rows = lookup([key], {key: pair} if pair else {}, rule)
            if missing or gaps:
                if missing:
                    report["missing"].append([u, j])
                if gaps:
                    report["score_gaps"].extend([u, j, cap] for _, cap in gaps)
                todo.append((d, a, bench, u, j, key, req, targets[u], rule))
            if not missing:
                report["hits"] += 1
                report["native_caps"][native] += 1
            found.extend(rows)
    check(not data and next(approved, None) is None, "unused archived record")
    if mode in ("execute", "resume") and todo:
        from .live import dispatch

        dispatch(live, todo, mode, authorization)
        return evaluate(paths, name, "cache-only")
    reference = ("level2" if full else model) if len(known) == 4 and not todo else None
    stats, pairs = aggregate(found, spec, reference) if not todo else ([], [])
    return dict(
        model=model,
        suite=name,
        mode=mode,
        models=reports,
        logical=len(rowkeys),
        views=len(found),
        unknown=sum(r["correct"] is None for r in found),
        summary=stats,
        pairs=pairs,
        verified_against=reference,
        protocol=cfg(model)["eval"],
        suite_sha=digest(spec),
        generation_gaps=sum(len(r["missing"]) for r in reports.values()),
        scoring_gaps=sum(len(r["score_gaps"]) for r in reports.values()),
    )
