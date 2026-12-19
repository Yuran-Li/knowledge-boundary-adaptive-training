"""Read back saved tables, checking independent accounting identities."""

import csv, math
from collections import Counter
from shared import *
from analyze import TARGET, ENDS, groups, K


def table(name):
    with (TARGET / (name + ".csv")).open() as f:
        for row in csv.DictReader(f):
            if name == "per_response":
                # Omni records boolean scores, Numina records floats.
                value = row["reward"]
                assert value in ("", "False", "True", "0", "1", "0.0", "1.0")
                row["reward"] = {"True": "1.0", "False": "0.0"}.get(value, value)
            yield row


def close(x, y):
    assert math.isclose(float(x), float(y), abs_tol=1e-9), (x, y)


def verify():
    receipt = read(TARGET / "analysis.json")
    for f, s in receipt["sha"].items():
        assert sha(TARGET / f) == s
    plan = read(ROOT / "preflight.json")
    assert (
        sha(ROOT / "preflight.json") == read(ROOT / "gpu_protocol_index.json")["plan"]
    )
    info = {}
    unknown = Counter()
    failures = Counter()
    new = 0
    for r in table("per_response"):
        k = (r["arm"], r["id"], int(r["sample_index"]))
        b = int(r["budget"])
        assert (k, b) not in info
        info[k, b] = r
        assert int(r["total"]) == int(r["original_length"]) + int(r["added"]) <= b
        if r["reward"] == "":
            unknown[r["arm"], b] += 1
            assert r["grade"] in ("ungradable_reference", "grading_failure")
            if r["grade"] == "grading_failure":
                failures[r["arm"], b] += 1
        if b == 8192:
            u = info[k, 4096]
            if u["eos"] == "True":
                assert dict(u, budget="8192") == r
            else:
                assert int(r["new_seed"]) == seed(k[1], k[2])
                assert int(r["added"]) > 0 and u["raw_finish"] == "length"
                new += 1
            assert (r["grade"] == "ungradable_reference") == (
                u["grade"] == "ungradable_reference"
            )
    assert len(info) == 43200 and new == plan["count"]
    costs = list(table("compute_costs"))
    assert sum(int(r["responses"]) for r in costs) == new
    assert sum(int(r["tokens"]) for r in costs) == sum(
        int(r["added"]) for r in info.values()
    )
    gs = groups()
    paired = {}
    for row in table("overall_performance"):
        g = row["group"]
        k = K[g]
        close(row["recovery"], float(row["gap8192"]) - float(row["gap4096"]))
        close(row["recovery"], float(row["G_gain"]) - float(row["C_gain"]))
        if row["metric"] != "avg":
            continue
        ids = [
            q
            for q in gs[g]
            if all(
                info[(a, q, j), b]["reward"] != ""
                for a in ARMS
                for b in ENDS
                for j in range(k)
            )
        ]
        assert len(ids) == int(row["N"])
        paired[g] = ids
        for b in ENDS:
            for a in ARMS:
                s = sum(
                    float(info[(a, q, j), b]["reward"]) for q in ids for j in range(k)
                )
                close(100 * s / (k * len(ids)), row[a[0] + str(b)])
    flows = list(table("paired_flows"))
    for r in table("paired_transitions"):
        if r["group"] == "AllCached":
            continue
        (f,) = [
            f
            for f in flows
            if f["group"] == r["group"]
            and f["definition"] == "exclude_terminal_eos"
            and f["error"] == "trunc_error"
            and f["budget"] == "4096"
        ]
        assert (
            r["total"]
            == f["C_correct_G_error" if r["arm"] == "G2" else "G_correct_C_error"]
        )
    for r in table("truncation_recovery"):
        n = int(r["total"])
        assert (
            n
            == int(r["stop"]) + int(r["again"])
            == sum(
                int(r[key])
                for key in (
                    "correct_stop",
                    "correct_cap",
                    "wrong_stop",
                    "unparsed_stop",
                    "wrong_cap",
                    "unknown",
                )
            )
        )
        if r["group"] in paired and len(gs[r["group"]]) == len(paired[r["group"]]):
            g = r["group"]
            a = r["arm"]
            net = sum(
                float(info[(a, q, j), 8192]["reward"])
                - float(info[(a, q, j), 4096]["reward"])
                for q in gs[g]
                for j in range(K[g])
            )
            close(net, r["net"])
    curves = list(table("budget_curves"))
    for g in gs:
        for a in ARMS:
            xs = [row for row in curves if row["group"] == g and row["arm"] == a]
            assert list(map(lambda x: int(x["budget"]), xs)) == list(BUDGETS)
            lens = [float(x["mean_tokens"]) for x in xs]
            assert lens == sorted(lens)
            for r in xs:
                limit = int(r["budget"])
                close(
                    r["actual_total_all"],
                    sum(
                        min(limit, int(info[(a, q, j), 8192]["total"]))
                        for q in gs[g]
                        for j in range(K[g])
                    ),
                )
    result = dict(
        responses=len(info),
        continued=new,
        new_tokens=sum(int(r["tokens"]) for r in costs),
        gpu_hours=sum(float(r["gpu_hours"]) for r in costs),
        unknown={str(k): v for k, v in unknown.items()},
        failures={str(k): v for k, v in failures.items()},
        N={g: len(v) for g, v in paired.items()},
    )
    print(result)
    out = TARGET / "verified.json"
    if out.exists():
        assert read(out) == result
    else:
        save(out, result)


if __name__ == "__main__":
    verify()
