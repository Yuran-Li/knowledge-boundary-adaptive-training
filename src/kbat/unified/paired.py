"""Pair complete evaluation populations on common eligible questions; no generation."""

from collections import defaultdict
from itertools import combinations
from ..common import check, read, sha, digest
from ..baseline.stats import aggregate, NAMES
from ..baseline import core


def compare(rows, spec):
    summary, _ = aggregate(rows, spec)
    arms = sorted({r["arm"] for r in rows})
    check(len(arms) >= 2, "different trained methods required")
    by = defaultdict(dict)
    for r in rows:
        key = (r["bench"], r["budget"], r["id"], r["draw"], r["seed"])
        check(key not in by[r["arm"]], "duplicate paired slot")
        by[r["arm"]][key] = r
    check(all(m.keys() == by[arms[0]].keys() for m in by.values()), "unaligned slots")
    pairs = []
    for b, (n, k) in spec["benchmarks"].items():
        for cap in spec["budgets"]:
            counts = {a: defaultdict(list) for a in arms}
            for a in arms:
                for (bench, budget, u, _, _), r in by[a].items():
                    if (bench, budget) == (b, cap):
                        counts[a][u].append(r)
                check(
                    len(counts[a]) == n
                    and all(len(v) == k for v in counts[a].values()),
                    "paired population",
                )
            for strict in (False, True):
                values = {}
                for a in arms:
                    values[a] = {}
                    for u, group in counts[a].items():
                        v = [
                            r["correct"] if not strict or r["eos"] else False
                            for r in group
                        ]
                        if None not in v:
                            values[a][u] = sum(v)
                for l, r in combinations(arms, 2):
                    for scope in (
                        ["pair", "four_common"] if len(arms) == 4 else ["pair"]
                    ):
                        ids = set.intersection(
                            *(
                                set(values[a])
                                for a in (arms if scope == "four_common" else (l, r))
                            )
                        )
                        check(ids, "empty paired denominator")
                        totals = [
                            (
                                sum(values[a][u] for u in ids),
                                sum(values[a][u] > 0 for u in ids),
                            )
                            for a in (l, r)
                        ]
                        net, cov = [x - y for x, y in zip(*totals)]
                        for i in (0, 1):
                            x, y = [
                                100 * t[i] / (len(ids) * (1 if i else k))
                                for t in totals
                            ]
                            pairs.append(
                                dict(
                                    bench=b,
                                    budget=cap,
                                    left=l,
                                    right=r,
                                    metric=NAMES[2 * strict + i],
                                    scope=scope,
                                    n=len(ids),
                                    left_pct=x,
                                    right_pct=y,
                                    pp=x - y,
                                    net_correct=net,
                                    net_covered=cov,
                                    net_repeated=net - cov,
                                )
                            )
    return dict(summary=summary, pairs=pairs)


def reports(roots):
    group = None
    suite = None
    rows = []
    arms = set()
    for root in roots:
        meta = read(root / "model.json")
        ident = meta["identity"]
        runtime = ident["runtime"]
        key = [
            ident[k]
            for k in (
                "source",
                "backend_identity",
                "model_identity",
                "dataset_identity",
                "runtime_identity",
            )
        ]
        check(
            ident["runtime_identity"] == digest(runtime)
            and runtime["suite"] == meta["suite"]
            and meta["method_id"] == ident["method_id"]
            and group in (None, key),
            "unmatched execution cohort",
        )
        group = key
        folder = root / "evaluation"
        m = read(folder / "manifest.json")
        check(
            m["model"] == digest(meta)
            and m["suite"] == meta["suite"]
            and m["result_manifest"] == sha(folder / "rows.json")
            and m["report_manifest"] == sha(folder / "report.json"),
            "report seal",
        )
        check(
            suite in (None, m["suite"]) and meta["method_id"] not in arms,
            "suite or duplicate method",
        )
        arms.add(meta["method_id"])
        suite = m["suite"]
        data = read(folder / "rows.json")
        check(
            all(r["arm"] == meta["method_id"] for r in data)
            and len(data) == m["views"],
            "method population",
        )
        rows.extend(data)
    return compare(rows, core.cfg(suite))
