import math, numpy as np


def metrics(x):
    k = len(x)
    assert k >= 1
    s = sum(r["correct"] == True for r in x)
    u = sum(r["correct"] == None for r in x)
    a = dict(s=s, u=u, lo=s / k, hi=(s + u) / k)
    if u:
        return a
    t = sum(bool(r["correct"] and r["eos"]) for r in x)
    a.update(
        strict_joint2=t * (t - 1) / (k * (k - 1)) if k > 1 else None,
        avg=s / k,
        coverage=float(s > 0),
        strict=sum(bool(r["correct"] and r["eos"]) for r in x) / k,
        atleast2=float(s >= 2) if k > 1 else None,
        joint2=s * (s - 1) / (k * (k - 1)) if k > 1 else None,
        parsed=sum(r["parsed"] for r in x) / k,
        truncated=sum(r["truncated"] for r in x) / k,
        length=sum(r["tokens"] for r in x) / k,
    )
    if k == 32:
        a["pass8_hypergeom"] = 1 - math.comb(32 - s, 8) / math.comb(32, 8)
    a["natural_pass"] = float(t > 0)
    return a


def boot(values):
    n = len(values)
    rng = np.random.default_rng(42)
    out = []
    assert n > 0 and np.isfinite(values).all()
    for _ in range(40):
        ix = rng.integers(n, size=(250, n))
        out.append(values[ix].mean(axis=1))
    return np.percentile(np.concatenate(out), [2.5, 97.5], axis=0)


def summarize(group, labels):
    from itertools import combinations

    names = [
        "avg",
        "coverage",
        "strict",
        "natural_pass",
        "parsed",
        "truncated",
        "length",
    ]
    result = {}
    for b, data in group.items():
        samples = {
            i: {k: metrics(t) for k, t in arms.items()}
            for i, arms in sorted(data.items())
        }

        def complete(keys):
            return [
                i
                for i, z in samples.items()
                if all(k in z and not z[k]["u"] for k in keys)
            ]

        common = complete(labels)
        rows = {}

        def array(k, ids):
            return np.array(
                [[samples[i][k][name] for name in names] for i in ids], float
            )

        for k in labels:
            rows[k] = dict(
                n=len(common), correct=sum(samples[i][k]["s"] for i in common)
            )
            if common:
                rows[k].update(zip(names, array(k, common).mean(0).tolist()))
        pairs = {}
        for a, k in combinations(labels, 2):
            ids = complete([k, a])
            if not ids:
                continue
            diffs = array(k, ids) - array(a, ids)
            ci = boot(diffs).T.tolist()
            pairs[k + "-" + a] = dict(
                n=len(ids),
                delta=dict(zip(names, diffs.mean(0).tolist())),
                ci95=dict(zip(names, ci)),
                common_n=len(common),
                common_delta=(
                    dict(
                        zip(
                            names,
                            (array(k, common) - array(a, common)).mean(0).tolist(),
                        )
                    )
                    if common
                    else {}
                ),
            )
        result[b] = dict(arms=rows, pairs=pairs)
    return result
