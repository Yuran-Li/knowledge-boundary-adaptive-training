"""Second implementation. Read only the frozen releases and the candidate's output tables."""

import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path


def csv_rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def audit(out, history, judge, rq2):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    groups = defaultdict(list)
    records = csv_rows(out / "disclosures.csv")
    assert len({x["key"] for x in records}) == len(records) == 1472
    for x in records:
        groups[x["qid"]].append(x)
    prior = {r["qid"]: r for r in csv_rows(history / "disclosure.csv")}
    assert groups.keys() == prior.keys() and len(groups) == 184

    def subst(row, col):
        return frozenset(json.loads(row[col]))

    nodes = defaultdict(dict)
    for n in csv_rows(out / "judgments.csv"):
        nodes[n["qid"], int(n["slot"])][n["node"]] = n
    totals = Counter()
    with (rq2 / "panel.jsonl").open() as f:
        for line in f:
            src = json.loads(line)
            q = src["qid"]
            rows = groups.pop(q)
            assert [int(x["slot"]) for x in rows] == list(range(8))
            edges = {n["id"]: set(n["parents"]) for n in src["dag"]["nodes"]}

            def depth(k):
                return 1 + max((depth(j) for j in edges[k]), default=0)

            order = sorted(edges, key=depth)
            roots = {k for k in edges if not edges[k]}
            for i, x in enumerate(rows):
                a = src["attempts"][i]
                ns = nodes[q, i]
                assert (
                    a["key"] == x["key"]
                    and ns.keys() == a["marks"].keys() == edges.keys()
                )
                for pref, yes in [
                    ("", {k for k, r in a["marks"].items() if r["label"] == "YES"}),
                    ("q", {k for k, r in ns.items() if r["pred"] == "Y"}),
                ]:
                    reached = set(yes)
                    for _ in range(len(edges)):
                        reached = {k for k in reached if edges[k] <= reached}
                    visible = {k for k, p in edges.items() if p <= reached}
                    assert (
                        reached == subst(x, pref + "r")
                        and visible - reached == subst(x, pref + "f")
                        and visible == subst(x, pref + "p")
                    )
                assert (
                    subst(x, "shared_static") == roots
                    and subst(x, "full_dag") == edges.keys()
                )
                assert subst(x, "p") == subst(x, "adaptive_f2")
                assert int(x["prompt_exact"]) == (subst(x, "p") == subst(x, "qp"))
                for field in ("shared_matched", "shared_static", "full_dag", "qp"):
                    if subst(x, field) != subst(x, "p"):
                        totals[field] += 1
                        totals[field + "_positions"] += int(x["N"])
            sizes = {
                subst(x, "p"): (len(subst(x, "p")), int(x["adaptive_f2_knowledge"]))
                for x in rows
            }

            def objective(c):
                distances = []
                for col, scale in enumerate(
                    [len(edges), int(rows[0]["full_dag_knowledge"])]
                ):
                    for weights in ([1] * 8, [int(x["N"]) for x in rows]):
                        target = sum(
                            Fraction(w, sum(weights)) * sizes[subst(x, "p")][col]
                            for w, x in zip(weights, rows)
                        )
                        distances.append(abs(target - sizes[c][col]) / scale)
                return sum(distances), sorted(order.index(k) for k in c)

            best = min(sizes, key=objective)
            assert all(subst(x, "shared_matched") == best for x in rows)
            old = prior[q]
            assert old["group"] == (
                "varied"
                if len(sizes) > 1
                else "same"
                if best == edges.keys()
                else "subset"
            )
            assert int(old["positions"]) == sum(int(x["N"]) for x in rows)
            assert int(old["affected"]) == sum(
                int(x["N"]) for x in rows if subst(x, "p") != edges.keys()
            )
            assert (
                float(old["teacher_tokens"])
                == sum(int(x["adaptive_f2_input"]) for x in rows) / 8
            )
    assert not groups
    assert csv_rows(judge / "results/confusion.csv") == csv_rows(out / "confusion.csv")
    old = csv_rows(judge / "results/k_classification.csv")
    for r in csv_rows(out / "judge_metrics.csv"):
        if r["dimension"] != "all" or r["rule"] == "valid_only":
            continue
        key = {"raw": "raw", "closed": "close"}[r["rule"]]
        base = next(s for s in old if s["group"] == "all" and s["rule"] == key)
        for field in ["TP", "FP", "FN", "FPR", "F1", "precision", "recall"]:
            assert abs(float(base[field]) - float(r[field.lower()])) < 1e-12

    def routes(p):
        rows = csv_rows(p)
        d = {(int(r["epoch"]), r["qid"]): (int(r["step"]), r["state"]) for r in rows}
        assert len(d) == len(rows) == 2048
        return d

    assert routes(out / "routes.csv") == routes(history / "native_grpo.csv")
    assert totals == dict(
        shared_matched=179,
        shared_matched_positions=995510,
        shared_static=518,
        shared_static_positions=2614219,
        full_dag=1091,
        full_dag_positions=5721782,
        qp=997,
        qp_positions=5268376,
    )
    print(
        json.dumps(
            dict(
                independent="PASS",
                totals=totals,
                comparisons=dict(questions=184, routes=2048, slots=1472),
                inputs={
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [
                        history / "native_grpo.csv",
                        history / "disclosure.csv",
                        judge / "results/confusion.csv",
                        judge / "results/k_classification.csv",
                    ]
                },
            )
        )
    )


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
