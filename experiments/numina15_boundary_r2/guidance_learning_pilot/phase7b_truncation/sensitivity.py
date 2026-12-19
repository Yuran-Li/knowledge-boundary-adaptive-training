"""Exploratory nonparametric missing-score bounds; no substitution in primary tables."""

from analyze import groups, K, METRICS, ENDS, value, transitions, write, TARGET, ARMS
from verify import table
from shared import read, sha
from collections import defaultdict


def interval(cells):
    # Each unknown could be either incorrect or correct. C and G are
    # independent here only in the sense of unrestricted missing outcomes.
    c, g, u, v = cells
    assert c[0] == c[1] and g[0] == g[1]
    base = g[0] - c[0]
    low = v[0] - u[1]
    high = v[1] - u[0]
    return dict(
        gap4096=base,
        gap8192_min=low,
        gap8192_max=high,
        recovery_min=low - base,
        recovery_max=high - base,
    )


def snapshot():
    data = defaultdict(dict)
    assert (
        sha(TARGET / "per_response.csv")
        == read(TARGET / "analysis.json")["sha"]["per_response.csv"]
    )
    for row in table("per_response"):
        for k in ("truncated", "eos", "continued", "tail128", "parseable", "same_box"):
            row[k] = row[k] == "True"
        row["added"] = int(row["added"])
        row["reward"] = float(row["reward"]) if row["reward"] else None
        data[row["arm"], row["id"], int(row["sample_index"])][int(row["budget"])] = row
    assert len(data) == 21600
    return data


def main():
    data = snapshot()
    bounds = []
    paired = []
    reasons = []
    for label, ids in groups().items():
        k = K[label]
        good = [
            i
            for i in ids
            if all(
                data[a, i, j][4096]["reward"] is not None
                for a in ARMS
                for j in range(k)
            )
        ]
        assert len(good) == (88 if label == "Omni" else len(ids))
        keys = [(i, j) for i in good for j in range(k)]
        paired.extend(transitions(data, label, keys))
        scores = {}
        for b in ENDS:
            for a in ARMS:
                scores[a, b] = []
                for i in good:
                    ys = [data[a, i, j][b]["reward"] for j in range(k)]
                    s = sum(t == 1 for t in ys)
                    miss = ys.count(None)
                    scores[a, b].append((s, s + miss))
                if b == 4096:
                    continue
                rs = [data[a, i, j][b] for i, j in keys]
                missing = [r for r in rs if r["reward"] is None]
                reasons.append(
                    dict(
                        group=label,
                        arm=a,
                        N=len(good),
                        K=k,
                        missing_responses=len(missing),
                        missing_questions=sum(s != t for s, t in scores[a, b]),
                        missing_at_cap=sum(r["truncated"] for r in missing),
                        missing_with_tail=sum(r["tail128"] for r in missing),
                        correct=sum(r["reward"] == 1 for r in rs),
                        old_correct=sum(
                            data[a, i, j][4096]["reward"] == 1 for i, j in keys
                        ),
                    )
                )
        for m in METRICS[label]:
            d = dict(group=label, metric=m, N=len(good), K=k)
            cells = []
            for b in ENDS:
                for a in ARMS:
                    lo, hi = [
                        100 * sum(value(s[h], k, m) for s in scores[a, b]) / len(good)
                        for h in (0, 1)
                    ]
                    cells.append((lo, hi))
                    if b == 8192:
                        d.update({a + "_min": lo, a + "_max": hi})
            bounds.append(dict(d, **interval(cells)))
    # Outcome partition only. Keep all paired responses in the denominator.
    from analyze import contrasts, np

    endings = []
    split = []
    for label, ids in groups().items():
        k = K[label]
        complete = [
            q
            for q in ids
            if all(
                data[a, q, j][b]["reward"] is not None
                for b in ENDS
                for a in ARMS
                for j in range(k)
            )
        ]
        for mode in ("eos", "truncated"):
            x = np.array(
                [
                    [
                        100
                        * sum(
                            data[a, q, j][b]["reward"] == 1 and data[a, q, j][b][mode]
                            for j in range(k)
                        )
                        / k
                        for b in ENDS
                        for a in ARMS
                    ]
                    for q in complete
                ],
                dtype=float,
            )
            split.append(
                dict(
                    group=label, N=len(complete), K=k, termination=mode, **contrasts(x)
                )
            )
        for a in ARMS:
            for b in ENDS:
                rs = [data[a, q, j][b] for q in complete for j in range(k)]
                correct = [r for r in rs if r["reward"] == 1]
                caps = [r for r in correct if r["truncated"]]
                stops = sum(r["eos"] for r in correct)
                assert len(correct) == len(caps) + stops
                endings.append(
                    dict(
                        group=label,
                        arm=a,
                        budget=b,
                        N=len(complete),
                        K=k,
                        total=len(rs),
                        correct=len(correct),
                        correct_eos=stops,
                        correct_cap=len(caps),
                        correct_cap_tail=sum(r["tail128"] for r in caps),
                    )
                )
    for name, rs in [
        ("correct_by_termination", endings),
        ("termination_bootstrap", split),
        ("missing_bounds", bounds),
        ("missing_audit", reasons),
        ("transitions_original_cohort", paired),
    ]:
        write(name, rs)


if __name__ == "__main__":
    main()
