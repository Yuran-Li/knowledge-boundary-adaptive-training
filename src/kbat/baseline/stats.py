"""Integer sufficient statistics on separately complete K-draw populations."""

from collections import defaultdict
from math import isclose
from ..common import check
from ..evaluation.metrics import metrics
from .core import table

NAMES = ("Avg", "Pass", "StrictAvg", "StrictPass")


def aggregate(rows, suite, reference=None):
    groups = defaultdict(list)
    for r in rows:
        groups[r["bench"], r["budget"], r["arm"], r["id"]].append(r)
    blocks = defaultdict(dict)
    unknown = defaultdict(lambda: [0, 0])
    for (bench, cap, arm, u), g in groups.items():
        k = suite["benchmarks"][bench][1]
        check(sorted(r["draw"] for r in g) == list(range(k)), "incomplete K")
        v = metrics(g)
        strict = [r["correct"] if r["eos"] else False for r in g]
        counts = unknown[bench, cap, arm]
        counts[0] += v["u"]
        counts[1] += strict.count(None)
        blocks[bench, cap, arm][u] = (
            None if v["u"] else v["s"],
            None if None in strict else sum(strict),
        )

    def selected(bench, cap, arms, strict):
        return set.intersection(
            *(
                {u for u, x in blocks[bench, cap, a].items() if x[strict] != None}
                for a in arms
            )
        )

    def total(b, c, a, ids, strict):
        counts = [blocks[b, c, a][u][strict] for u in ids]
        return sum(counts), sum(n > 0 for n in counts)

    def compare(row, ref, keys):
        for key in keys:
            check(
                isclose(float(row[key]), float(ref[key]), abs_tol=1e-8),
                "historical " + key + " " + str(row["bench"]),
            )

    out = []
    pairs = []
    arms = sorted({a for _, _, a in blocks})
    for (b, c, a), group in blocks.items():
        n, k = suite["benchmarks"][b]
        check(len(group) == n, "wrong denominator")
        for scope in (["own", "four_common"] if len(arms) == 4 else ["own"]):
            raw, strict_unknown = unknown[b, c, a]
            row = dict(
                bench=b,
                arm=a,
                budget=c,
                scope=scope,
                slots=n * k,
                unknown=raw,
                strict_unknown=strict_unknown,
            )
            for i, name in enumerate(NAMES):
                ids = selected(b, c, arms if scope == "four_common" else [a], i // 2)
                t = total(b, c, a, ids, i // 2)[i % 2]
                row.update(
                    {
                        name + "_n": len(ids),
                        name + "_total": t,
                        name: (
                            100 * t / (len(ids) * (1 if i % 2 else k)) if ids else None
                        ),
                    }
                )
            out.append(row)
    if reference:
        expected = table(reference + "/results.csv")
        check(
            len(expected) == len(blocks) * (2 if "scope" in expected[0] else 1),
            "summary cardinality",
        )
        index = {(r["bench"], r["arm"], r["budget"], r["scope"]): r for r in out}
        for ref in expected:
            r = index[
                ref["bench"], ref["arm"], int(ref["budget"]), ref.get("scope", "own")
            ]
            if reference != "level2":
                ref.update({k: float(ref[k]) * 100 for k in NAMES})
            compare(
                r,
                ref,
                [
                    "slots",
                    "unknown",
                    "strict_unknown",
                    *(k + s for k in NAMES for s in ("", "_total", "_n")),
                ],
            )
        for ref in table(reference + "/paired_deltas.csv"):
            a, o, b, c = ref["left"], ref["right"], ref["bench"], int(ref["budget"])
            i = NAMES.index(ref["metric"])
            k = suite["benchmarks"][b][1]
            ids = selected(
                b, c, arms if ref["scope"] == "four_common" else [a, o], i // 2
            )
            l, r = [total(b, c, arm, ids, i // 2) for arm in (a, o)]
            lp, rp = [100 * v[i % 2] / (len(ids) * (1 if i % 2 else k)) for v in (l, r)]
            count, coverage = [x - y for x, y in zip(l, r)]
            row = dict(
                bench=b,
                left=a,
                right=o,
                budget=c,
                metric=ref["metric"],
                scope=ref["scope"],
                n=len(ids),
                left_pct=lp,
                right_pct=rp,
                pp=lp - rp,
                net_correct=count,
                net_covered=coverage,
                net_repeated=count - coverage,
            )
            compare(
                row,
                ref,
                [
                    "n",
                    "left_pct",
                    "right_pct",
                    "pp",
                    "net_correct",
                    "net_covered",
                    "net_repeated",
                ],
            )
            pairs.append(row)
        check(len(pairs) == len(suite["benchmarks"]) * 96, "paired rows")
    return out, pairs
