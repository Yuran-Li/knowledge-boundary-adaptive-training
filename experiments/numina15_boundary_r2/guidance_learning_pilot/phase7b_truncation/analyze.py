"""Paired question bootstrap, transition accounting, and compute audit."""

from shared import *
from records import gather
from collections import Counter
import numpy as np
import csv, subprocess, time

TARGET = ROOT / "results"
METRICS = {
    "P": ["avg", "pass", "repeat", "joint"],
    "All-correct": ["avg", "all"],
    "Mixed": ["avg"],
    "Numina": ["avg"],
    "Omni": ["avg", "pass"],
    "Zero": ["avg", "pass"],
    "OtherZero": ["avg", "pass"],
    "High": ["avg"],
}
K = {
    "P": 8,
    "All-correct": 4,
    "Mixed": 4,
    "Numina": 4,
    "Omni": 8,
    "Zero": 8,
    "OtherZero": 8,
    "High": 8,
}
ENDS = (4096, 8192)


def write(name, records):
    records = iter(records)
    first = next(records)
    dest = TARGET / (name + ".csv")
    tmp = dest.with_suffix(".partial")
    with tmp.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(records)
    if dest.exists():
        assert sha(tmp) == sha(dest)
        tmp.unlink()
    else:
        tmp.replace(dest)


def groups():
    q = read(G / "questions.json")
    ps = set(read(G / "protocol.json")["P"])
    sets = {d: [i for i, r in q.items() if r["domain"] == d] for d in DOMAINS}
    sets.update(
        P=[i for i in sets["Zero"] if i in ps],
        OtherZero=[i for i in sets["Zero"] if i not in ps],
        Numina=[i for i, r in q.items() if r["domain"] != "Omni"],
        High=[i for i in sets["Omni"] if q[i]["region"] == "high"],
    )
    assert {k: len(v) for k, v in sets.items()} == dict(
        DOMAINS, P=402, OtherZero=98, Numina=2000, High=40
    )
    return sets


def bootstrap(x):
    # One shared row index selects all four cells, retaining all K outputs.
    rng = np.random.default_rng(42)
    n = len(x)
    reps = np.concatenate(
        [x[rng.integers(n, size=(100, n))].mean(axis=1) for _ in range(100)]
    )
    return x.mean(axis=0), *np.quantile(reps, [0.025, 0.975], axis=0)


def contrasts(x):
    c, g, u, v = x.T
    mat = np.column_stack([c, g, g - c, u, v, v - u, (v - g) - (u - c), u - c, v - g])
    assert np.allclose(mat[:, 6], mat[:, 5] - mat[:, 2])
    est, lo, hi = bootstrap(mat)
    names = [
        "C4096",
        "G4096",
        "gap4096",
        "C8192",
        "G8192",
        "gap8192",
        "recovery",
        "C_gain",
        "G_gain",
    ]
    return {
        k: float(v)
        for cols, values in [
            (names, est),
            ([i + "_lo" for i in names], lo),
            ([i + "_hi" for i in names], hi),
        ]
        for k, v in zip(cols, values, strict=True)
    }


def value(s, k, m):
    return dict(
        avg=s / k,
        repeat=s >= 2,
        joint=s * (s - 1) / (k * (k - 1)),
        all=s == k,
        **{"pass": s >= 1},
    )[m]


def pct(n, d):
    return n * 100 / d if d else None


def dist(a):
    return (
        dict(
            zip(
                ["mean", "median", "p90", "p95", "p99"],
                [np.mean(a), *np.percentile(a, [50, 90, 95, 99])],
                strict=True,
            )
        )
        if a
        else dict.fromkeys(["mean", "median", "p90", "p95", "p99"])
    )


def outcome(r):
    if r["reward"] is None:
        return "unknown"
    if r["reward"]:
        return "correct_cap" if r["truncated"] else "correct_stop"
    if r["truncated"]:
        return "wrong_cap"
    return "wrong_stop" if r["parseable"] else "unparsed_stop"


def recovery(group, arm, pairs):
    before = [u for u, v in pairs]
    after = [v for u, v in pairs]
    outcomes = Counter(map(outcome, after))
    n = len(pairs)
    stop = sum(r["eos"] for r in after)
    ww = Counter((u["reward"], v["reward"]) for u, v in pairs)
    r = dict(group=group, arm=arm, total=n, known=n - outcomes["unknown"])
    for k in (
        "correct_stop",
        "correct_cap",
        "wrong_stop",
        "unparsed_stop",
        "wrong_cap",
        "unknown",
    ):
        r[k] = outcomes[k]
    r.update(
        stop=stop,
        again=n - stop,
        stop_pct=pct(stop, n),
        again_pct=pct(n - stop, n),
        old_correct=sum(x["reward"] == 1 for x in before),
        new_correct=outcomes["correct_stop"] + outcomes["correct_cap"],
        wrong_to_correct=ww[0, 1],
        correct_to_wrong=ww[1, 0],
        wrong_pairs=ww[0, 1] + ww[0, 0],
        correct_pairs=ww[1, 0] + ww[1, 1],
        tail128=sum(x["tail128"] for x in after),
        again_tail128=sum(x["tail128"] and x["truncated"] for x in after),
        **dist([y["added"] for y in after]),
    )
    r.update(
        final_correct_pct=pct(r["new_correct"], r["known"]),
        rescue_pct=pct(ww[0, 1], r["wrong_pairs"]),
        reversal_pct=pct(ww[1, 0], r["correct_pairs"]),
        net=ww[0, 1] - ww[1, 0],
    )
    return r


def length(group, a, b, kind, rs):
    n = len(rs)
    return dict(
        group=group,
        arm=a,
        budget=b,
        subset=kind,
        n=n,
        **dist([r["total"] for r in rs]),
        dup8_pct=100 * np.mean([r["dup8"] for r in rs]) if n else None,
        **{
            k + "_pct": pct(sum(bool(r[k]) for r in rs), n)
            for k in ["tail128", "same_box", "eos", "truncated"]
        },
        tail128=sum(r["tail128"] for r in rs),
        boxes_ge2_pct=pct(sum(r["box_count"] >= 2 for r in rs), n),
        parseable_pct=pct(
            sum(bool(r["parseable"]) for r in rs if r["reward"] is not None),
            sum(r["reward"] is not None for r in rs),
        ),
    )


def transitions(data, label, keys):
    for weak, strong in [("G2", "C2"), ("C2", "G2")]:
        pairs = []
        other_correct = both_right = 0
        for i, j in keys:
            x = data[weak, i, j]
            y = data[strong, i, j]
            if (
                y[4096]["reward"] == 1
                and x[4096]["reward"] == 0
                and x[4096]["continued"]
            ):
                pairs.append((x[4096], x[8192]))
                other_correct += int(y[8192]["reward"] == 1)
                both_right += int(y[8192]["reward"] == x[8192]["reward"] == 1)
        yield dict(
            recovery(label, weak, pairs),
            correct_arm_4096=strong,
            original_winner_still_correct=other_correct,
            both_now_correct=both_right,
        )


def flow(data, label, ids, k):
    # Reproduce the old finish_reason definition, then isolate true EOS ties.
    for cap in ENDS:
        for raw in [True, False]:
            for kind in ["trunc_error", "natural_error", "all_errors"]:
                counts = []
                for i in ids:
                    row = []
                    for weak, strong in [("G2", "C2"), ("C2", "G2")]:
                        num = 0
                        for j in range(k):
                            x, y = data[weak, i, j][cap], data[strong, i, j][cap]
                            hit = x["raw_finish"] == "length" if raw else x["truncated"]
                            num += int(
                                x["reward"] == 0
                                and y["reward"] == 1
                                and (
                                    kind == "all_errors"
                                    or (kind == "trunc_error") == hit
                                )
                            )
                        row.append(num)
                    counts.append(row)
                v = np.array(counts)
                yield dict(
                    group=label,
                    N=len(ids),
                    K=k,
                    budget=cap,
                    definition="raw" if raw else "exclude_terminal_eos",
                    error=kind,
                    C_correct_G_error=int(v[:, 0].sum()),
                    G_correct_C_error=int(v[:, 1].sum()),
                    G_minus_C=int((v[:, 1] - v[:, 0]).sum()),
                )


def mask(data, ids, k, caps):
    eligible = []
    missing = Counter()
    for i in ids:
        errors = {
            r["grade"]
            for a in ARMS
            for j in range(k)
            for b in caps
            for r in [data[a, i, j][b]]
            if r["reward"] is None
        }
        if errors:
            missing["+".join(sorted(errors))] += 1
        else:
            eligible.append(i)
    return eligible, dict(missing)


def summarize(data):
    overall = []
    comparisons = []
    curves = []
    questions = []
    flows = []
    trans = []
    recover = []
    lengths = []
    gs = groups()
    for label, metrics in METRICS.items():
        ids = gs[label]
        k = K[label]
        good, excluded = mask(data, ids, k, ENDS)
        allgood, omit = mask(data, ids, k, BUDGETS)
        d = dict(
            group=label,
            K=k,
            N=len(good),
            eligible=len(ids),
            missing_pct=pct(len(ids) - len(good), len(ids)),
            excluded=json.dumps(excluded),
        )
        cells = {
            (i, a, b): [data[a, i, j][b] for j in range(k)]
            for i in ids
            for a in ARMS
            for b in BUDGETS
        }
        scores = {
            key: sum(int(r["reward"]) for r in rs)
            if all(r["reward"] is not None for r in rs)
            else None
            for key, rs in cells.items()
        }
        for i in ids:
            questions.append(
                dict(
                    id=i,
                    group=label,
                    K=k,
                    paired=i in good,
                    curve_paired=i in allgood,
                    **{
                        f"{a}_{b}_{metric}": val
                        for a in ARMS
                        for b in BUDGETS
                        for metric, val in [
                            ("s", scores[i, a, b]),
                            ("tokens", sum(r["total"] for r in cells[i, a, b])),
                            ("truncated", sum(r["truncated"] for r in cells[i, a, b])),
                        ]
                    },
                )
            )
        for m in metrics + ["truncated", "tokens", "parseable"]:

            def measure(i, a, b):
                if m in metrics:
                    return value(scores[i, a, b], k, m) * 100
                if m == "tokens":
                    return sum(r["total"] for r in cells[i, a, b]) / k
                return 100 * sum(bool(r[m]) for r in cells[i, a, b]) / k

            x = np.array(
                [[measure(i, a, b) for b in ENDS for a in ARMS] for i in good], float
            )
            result = dict(
                d, metric=m, unit="tokens" if m == "tokens" else "pp", **contrasts(x)
            )
            comparisons.append(result)
            if m in metrics:
                overall.append(result)
        for b in BUDGETS:
            for a in ARMS:
                total = [r for i in ids for r in cells[i, a, b]]
                sub = [r for i in allgood for r in cells[i, a, b]]
                curves.append(
                    dict(
                        group=label,
                        arm=a,
                        K=k,
                        budget=b,
                        N=len(allgood),
                        eligible=len(ids),
                        excluded=json.dumps(omit),
                        avg_pct=100 * np.mean([r["reward"] for r in sub]),
                        mean_tokens=np.mean([r["total"] for r in sub]),
                        mean_tokens_all=np.mean([r["total"] for r in total]),
                        actual_total_all=sum(r["total"] for r in total),
                    )
                )
        keys = [(i, j) for i in good for j in range(k)]
        trans.extend(transitions(data, label, keys))
        flows.extend(flow(data, label, good, k))
        for part, subset in [("full", ids), ("paired", good)]:
            if part == "paired" and ids == good:
                continue
            describe(
                data,
                label if part == "full" else label + "_paired",
                [(i, j) for i in subset for j in range(k)],
                recover,
                lengths,
            )
    allkeys = [(i, j) for a, i, j in data if a == "C2"]
    describe(data, "AllCached", allkeys, recover, lengths)
    trans.extend(transitions(data, "AllCached", allkeys))
    assert sum(r["total"] for r in recover if r["group"] == "AllCached") == 7224
    for name, rs in [
        ("overall_performance", overall),
        ("paired_comparisons", comparisons),
        ("budget_curves", curves),
        ("per_question", questions),
        ("paired_flows", flows),
        ("paired_transitions", trans),
        ("truncation_recovery", recover),
        ("length_analysis", lengths),
    ]:
        write(name, rs)


def describe(data, label, keys, recover, lengths):
    for a in ARMS:
        pairs = [
            (data[a, i, j][4096], data[a, i, j][8192])
            for i, j in keys
            if data[a, i, j][4096]["continued"]
        ]
        recover.append(recovery(label, a, pairs))
        for b in ENDS:
            rs = [data[a, i, j][b] for i, j in keys]
            for kind, part in [
                ("all", rs),
                ("correct", [r for r in rs if r["reward"] == 1]),
                ("error", [r for r in rs if r["reward"] == 0]),
                ("truncated", [r for r in rs if r["truncated"]]),
                ("continued", [r for r in rs if r["continued"]]),
                ("unknown", [r for r in rs if r["reward"] is None]),
            ]:
                lengths.append(length(label, a, b, kind, part))


def costs(plan):
    receipts = [read(p) for p in (ROOT / "cost").glob("*.json")]
    assert all("end" in r for r in receipts)
    for r in receipts:
        r["gpu_hours"] = (r["end"] - r["start"]) / 3600
        r["responses"] = r["tokens"] = 0
    for name in plan["shards"]:
        s = read(ROOT / "suffix" / f"{name}.json")
        (r,) = [
            r
            for r in receipts
            if r["gpu"] == s["gpu"] and r["start"] <= s["start"] <= s["end"] <= r["end"]
        ]
        r["responses"] += len(s["items"])
        r["tokens"] += sum(len(x["ids"]) for x in s["items"])
    assert sum(r["responses"] for r in receipts) == plan["count"]
    write("compute_costs", sorted(receipts, key=lambda x: x["start"]))


def main():
    plan = read(ROOT / "preflight.json")
    assert sha(G / "protocol.json") == plan["protocol"]
    TARGET.mkdir(exist_ok=True)
    if (TARGET / "analysis.json").exists():
        return
    data = dict(gather(plan))
    assert len(data) == 21600
    write(
        "per_response",
        (dict(caps[b], budget=b) for caps in data.values() for b in ENDS),
    )
    summarize(data)
    costs(plan)
    save(
        TARGET / "analysis.json",
        dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            end=time.time(),
            sha={f.name: sha(f) for f in TARGET.glob("*.csv")},
        ),
    )


if __name__ == "__main__":
    with lock(ROOT / "analysis.lock") as acquired:
        assert acquired
        main()
