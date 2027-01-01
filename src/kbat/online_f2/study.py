"""Deterministic descriptive analyses. No label repair, fitting or resampling."""

import csv
import json
import math
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from ..common import lines, read, sha, write
from .replay import table


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def by(items, f):
    d = defaultdict(list)
    for r in items:
        d[f(r)].append(r)
    return d


def safe(a, b):
    return a / b if b else None


def analyze(out, rq2):
    ns = rows(out / "judgments.csv")
    rs = rows(out / "disclosures.csv")
    matrix = Counter((a["gold"], a["pred"]) for a in ns)
    table(
        out / "confusion.csv",
        [
            dict(reference=y, **{k: matrix[y, k] for k in "YPNUX"})
            for y in ["YES", "PARTIAL", "NO", "UNKNOWN"]
        ],
    )
    perf = []
    for dim, key in [
        ("all", lambda x: "all"),
        ("depth", lambda x: x["depth"]),
        ("size", lambda x: x["size"]),
        ("syntax", lambda x: x["relation"]),
    ]:
        for val, group in by(ns, key).items():
            for how in ["raw", "valid_only", "closed"]:
                obs = [
                    x
                    for x in group
                    if how != "valid_only" or x["pred"] in ("Y", "P", "N")
                ]
                t = Counter(
                    (a["gold_closed"] == "1", a["pred_closed"] == "1")
                    if how == "closed"
                    else (a["gold"] == "YES", a["pred"] == "Y")
                    for a in obs
                )
                tp, fp, fn, tn = t[1, 1], t[0, 1], t[1, 0], t[0, 0]
                perf.append(
                    dict(
                        dimension=dim,
                        level=val,
                        rule=how,
                        n=len(obs),
                        tp=tp,
                        fp=fp,
                        fn=fn,
                        tn=tn,
                        x=sum(x["pred"] == "X" for x in group),
                        u=sum(x["pred"] == "U" for x in group),
                        precision=safe(tp, tp + fp),
                        recall=safe(tp, tp + fn),
                        f1=safe(2 * tp, 2 * tp + fp + fn),
                        fpr=safe(fp, fp + tn),
                    )
                )
    table(out / "judge_metrics.csv", perf)
    grouped = by(rs, lambda a: a["qid"])
    bykey = by(ns, lambda a: (a["qid"], a["slot"]))
    graphs = {x["qid"]: x["dag"]["nodes"] for x in lines(rq2 / "panel.jsonl")}
    for row in rs:
        for name in [
            "r",
            "f",
            "p",
            "qr",
            "qf",
            "qp",
            "upper",
            "full_dag",
            "adaptive_f2",
            "shared_static",
            "shared_matched",
        ]:
            row[name] = frozenset(json.loads(row[name]))
        assert row["p"] == row["adaptive_f2"] and (row["p"] == row["qp"]) == bool(
            int(row["prompt_exact"])
        )
        row["N"] = int(row["N"])
        # Enumerate unknown completions. A non-Y known judgment never opens a node.
        q = row["qid"]
        entries = bykey[q, row["slot"]]
        unknown = [x["node"] for x in entries if x["pred"] in ("U", "X")]
        fixed = {x["node"] for x in entries if x["pred"] == "Y"}
        candidates = set()
        for bits in product((False, True), repeat=len(unknown)):
            yes = fixed | {k for k, b in zip(unknown, bits) if b}
            r = set()
            while True:
                eligible = {n["id"] for n in graphs[q] if set(n["parents"]) <= r}
                if not (eligible & yes) - r:
                    break
                r |= eligible & yes
            candidates.add(frozenset(eligible))
        assert row["qp"] in candidates and row["upper"] in candidates
        row["necessary"] = row["p"] not in candidates
        row["possible"] = candidates != {row["p"]}
    n = sum(v["N"] for v in rs)
    bounds = {
        k: dict(
            rows=sum(int(v[k]) for v in rs),
            positions=sum(v["N"] * int(v[k]) for v in rs),
        )
        for k in ["necessary", "possible", "invalid"]
    }
    metrics = []
    for field, ref in [
        ("qr", "r"),
        ("qf", "f"),
        ("qp", "p"),
        ("full_dag", "p"),
        ("shared_matched", "p"),
        ("shared_static", "p"),
        ("adaptive_f2", "p"),
    ]:
        is_q = field.startswith("q")
        for scope in ["all", "valid"] if is_q else ["all", "varied", "constant"]:
            use = [
                a
                for q, rr in grouped.items()
                for a in rr
                if scope == "all"
                or (scope == "valid" and not int(a["invalid"]))
                or (scope == "varied" and len({t["p"] for t in rr}) > 1)
                or (scope == "constant" and len({t["p"] for t in rr}) == 1)
            ]
            x = Counter()
            jac = []
            changed = set()
            for v in use:
                a, b = v[field], v[ref]
                diff = a != b
                if diff:
                    changed.add(v["qid"])
                jac.append(len(a & b) / len(a | b) if a | b else 1.0)
                x["N"] += v["N"]
                x["changed"] += diff
                x["affected"] += v["N"] * diff
                x["added"] += len(a - b)
                x["missing"] += len(b - a)
                x["over"] += bool(a - b)
                x["under"] += bool(b - a)
                x["both"] += bool(a - b and b - a)
            metrics.append(
                dict(
                    field=field,
                    scope=scope,
                    questions=len({v["qid"] for v in use}),
                    n=len(use),
                    changed_questions=len(changed),
                    exact=1 - x["changed"] / len(use),
                    jaccard=float(np.mean(jac)),
                    **x,
                    affected_fraction=x["affected"] / x["N"],
                )
            )
    table(out / "sets.csv", metrics)
    exposure = []
    question = []
    structure = Counter()
    complete = Counter()
    for q, rr in grouped.items():
        ref = len({v["p"] for v in rr})
        pred = len({v["qp"] for v in rr})
        structure[
            "varied" if ref > 1 else "constant", "varied" if pred > 1 else "constant"
        ] += 1
        if not any(int(v["invalid"]) for v in rr):
            complete[
                ("varied" if ref > 1 else "constant")
                + "->"
                + ("varied" if pred > 1 else "constant")
            ] += 1
        for meth in [
            "adaptive_f2",
            "full_dag",
            "shared_matched",
            "shared_static",
            "qwen",
        ]:
            field = "qp" if meth == "qwen" else meth
            node = np.array([len(v[field]) for v in rr])
            weight = np.array([v["N"] for v in rr])
            know = np.array([int(v[meth + "_knowledge"]) for v in rr])
            inp = np.array([int(v[meth + "_input"]) for v in rr])

            def delta(t):
                return np.array(
                    [
                        len(v["p"]) if t == "nodes" else int(v["adaptive_f2_" + t])
                        for v in rr
                    ]
                )

            z = dict(
                qid=q,
                method=meth,
                ref_variants=ref,
                variants=len({v[field] for v in rr}),
                positions=int(weight.sum()),
            )
            for name, value in [("nodes", node), ("knowledge", know), ("input", inp)]:
                dv = value - delta(name)
                z[name] = float(value.mean())
                z[name + "_delta"] = float(dv.mean())
                z[name + "_weighted_delta"] = float(dv @ weight / weight.sum())
                z[name + "_weight_sum"] = int(value @ weight)
            question.append(z)
    for meth, qq in by(question, lambda a: a["method"]).items():
        d = dict(method=meth, positions=n)
        for k in ["nodes", "knowledge", "input"]:
            d[k] = float(np.mean([q[k] for q in qq]))
            d[k + "_weighted"] = sum(q[k + "_weight_sum"] for q in qq) / n
            d[k + "_mae"] = float(np.mean([abs(q[k + "_delta"]) for q in qq]))
            d[k + "_weighted_mae"] = float(
                np.mean([abs(q[k + "_weighted_delta"]) for q in qq])
            )
        d["teacher_forward_tokens"] = n + round(d["input"] * len(rs))
        exposure.append(d)
    table(out / "per_question.csv", question)
    table(out / "exposure.csv", exposure)
    write(
        out / "judge_summary.json",
        dict(
            bounds=bounds,
            complete=complete,
            collapsed={a + "->" + b: v for (a, b), v in structure.items()},
            native_positions=n,
            expert_mean=float(np.mean([int(r["expert"]) for r in rs])),
        ),
    )
    return exposure


def costs(out, judge, grpo, luna):
    z = read(out / "replay.json")["online"]
    q = sum(x["Z"] for x in z["epochs"])
    n = q * 8
    bill = list(lines(luna / "billing.jsonl"))
    assert len(bill) == 195
    historic = sum(float(v["estimated_usd"]) for v in bill)
    assert abs(historic - 1.41370519) < 1e-7
    receipts = luna / "private/responses"
    durations = [read(p)["seconds"] for p in receipts.glob("*.timing")]
    counts = Counter()
    for p in receipts.glob("*.body"):
        body = read(p)
        counts["responses"] += 1
        counts["with_logprobs"] += any(
            v.get("logprobs") is not None for v in body.get("choices", [])
        )
    assert len(durations) == counts["responses"] == len(bill)
    c = read(judge / "results/cost_summary.json")
    bystep = [int(x["zero"]) for x in rows(out / "batches.csv") if int(x["zero"])]
    req = rows(judge / "results/request_stats.csv")
    overhead = sum(int(v["nin"]) - int(v["student"]) for v in req) / len(req)
    est_in = round(z["zero_tokens"] + overhead * n)
    est_out = round(sum(int(v["nout"]) for v in req) * n / len(req))
    # Only remove repeated question/rubric overhead as a scenario, keep all response IDs.
    plans = []
    for name, scale in [("single", 8), ("grouped", 1)]:
        for keep in [1.0] if scale == 8 else [0.125, 0.5, 1.0]:
            tin = round(z["zero_tokens"] + overhead * n * keep)
            for mult in (1, 4, 10):
                for parallel in (1, 8, 32, 48):
                    waves = sum(math.ceil(k * scale / parallel) for k in bystep)
                    plans.append(
                        dict(
                            mode=name,
                            requests=q * scale,
                            retain_overhead=keep,
                            output_multiple=mult,
                            concurrency=parallel,
                            waves=waves,
                            inputs=tin,
                            outputs=est_out * mult,
                            estimated_usd=(tin * 0.10 + est_out * mult * 0.50) / 1e6,
                            wait_5s=5 * waves,
                            wait_20s=20 * waves,
                            wait_60s=60 * waves,
                        )
                    )
    table(out / "cost_sensitivity.csv", plans)
    t = max(
        (grpo / "g0/logs/telemetry").glob("events-*.jsonl"),
        key=lambda p: p.stat().st_size,
    )
    events = defaultdict(list)
    for a in lines(t):
        if a.get("ok") and a["stage"] in (
            "rank_compute",
            "batch",
            "generation",
            "optimizer",
            "commit",
            "export",
        ):
            events[a["stage"]].append(a["seconds"])
    assert len(events["batch"]) == len(events["rank_compute"]) == 128
    v = grpo / "g0/vault" / grpo.name / "vast68774842/g0"
    idx = read(v / "indexes" / z["point"])["files"]
    mixed = 0
    for i in range(1, 129):
        mixed += sum(
            x["length"]
            for x in read(v / "objects" / idx[f"diagnostics-{i:03}.json"])["rows"]
        )
    totals = {k: sum(a) for k, a in events.items()}
    base = totals["rank_compute"] * z["zero_tokens"] / mixed
    write(
        out / "cost.json",
        dict(
            old_latency_percentiles=np.percentile(durations, [50, 90, 99]).tolist(),
            old_response_audit=dict(counts),
            zero=q,
            trajectories=n,
            nodes_proxy=round(n * 6384 / 1472),
            estimated_input=est_in,
            estimated_output=est_out,
            judge_steps=len(bystep),
            peak=max(bystep) * 8,
            local_serial=c["serial_estimate_s"] * q / 184,
            local_parallel=c["formal_wall"] * q / 184,
            local_peak_GiB=c["max_total_GiB"],
            timings=totals,
            mixed_positions=mixed,
            zero_seconds_proxy=base,
            historical_luna_usd=historic,
            historical_requests=len(bill),
            historical_success=sum(x["status"] == "complete" for x in bill),
            luna_groups=sum(1 for _ in lines(luna / "private/inputs.jsonl")),
            luna_files={
                p.name: len(list(p.glob("*")))
                for p in (luna / "private").iterdir()
                if p.name in ("results", "responses")
            },
            telemetry=sha(t),
        ),
    )
