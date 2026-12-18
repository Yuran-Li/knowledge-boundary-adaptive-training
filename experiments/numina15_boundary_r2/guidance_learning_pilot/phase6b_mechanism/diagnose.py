"""Exploratory CPU diagnostics on frozen training summaries and scored evaluations."""

import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ["KBAT_RUNS"]).resolve()
G = (
    Path(os.environ["KBAT_HISTORY"])
    / "experiments/numina15_boundary_r2/guidance_learning_pilot"
)
A = G / "phase5a_kbat"
C = G / "phase5b_no_sft"
E = ROOT / "e2-eaft-r2-20261217/outputs"
ARMS = ["R1", "A2", "E2", "C2"]
PAIRS = [("A2", "E2"), ("A2", "C2"), ("E2", "C2")]
GROUPS = ["A_only", "E_only", "both", "neither"]
LEVELS = ["0", "1", "2-3", "4-7", "8"]
FEATS = [
    "mean_weight",
    "tokens",
    "reference_nll",
    "I_pair",
    "overall_entropy",
    "relation_pass",
    "R1_rate",
    "H_parseable",
    "H_trunc",
]
NREP = 10000
SEED = 42


def load(p):
    return json.loads(p.read_text())


def save(name, rows):
    pd.DataFrame(rows).to_csv(
        OUT / (name + ".csv"), index=False, float_format="%.12g", na_rep=""
    )


def sample_means(arr, rng=None):
    # All metrics and arms for one question stay in the same row.
    a = np.asarray(arr, float)
    n = len(a)
    if rng is None:
        rng = np.random.default_rng(SEED)
    result = []
    for _ in range(NREP // 250):
        index = rng.integers(n, size=(250, n))
        freq = np.bincount(
            (index + n * np.arange(250)[:, None]).ravel(), minlength=250 * n
        ).reshape(250, n)
        result.append(freq @ a / n)
    return np.concatenate(result, axis=0)


def interval(a):
    return np.quantile(a, [0.025, 0.975], axis=0)


def comparison(rows, meta, frame):
    low, high = interval(sample_means(frame))
    for i, (m, v) in enumerate(frame.mean().items()):
        rows.append(
            dict(**meta, metric=m, n=len(frame), estimate=v, lo=low[i], hi=high[i])
        )


def inputs():
    qs = load(E / "questions.json")
    records = []
    for q in qs:
        rec = {k: q[k] for k in ["id", "domain", "P", "k"]}
        for name in ARMS:
            x = q["arms"][name]
            rec[name] = np.nan if x["unknown"] else x["s"]
            rec[name + "_unknown"] = "|".join(sorted({r for idx, r in x["unknown"]}))
        records.append(rec)
    q = pd.DataFrame(records).set_index("id", verify_integrity=True)
    strata = pd.read_csv(G / "phase6a_guidance_credit/strata_manifest.csv").set_index(
        "id"
    )
    q["stratum"] = strata.stratum
    assert (
        set(q.index[q.P]) == set(strata.index[strata.stratum == "P"])
        and q.P.sum() == 402
    )
    assert q.loc[q.P, "R1"].eq(0).all()
    q["R1_rate"] = q.R1 / q.k
    rows = []
    for b in range(251, 501):
        m = load(E / f"formal/E/batches/{b:04}/metrics.json")
        active = sum(v["action"] != "SKIP" for v in m["visits"].values())
        for i, r in m["eaft"].items():
            assert sum(r["bins"]) == r["tokens"] and m["visits"][i]["action"] == "SFT"
            rows.append(dict(id=i, batch=b, active=active, **r))
    t = (
        pd.DataFrame(rows)
        .set_index("id", verify_integrity=True)
        .rename(columns={"mean": "mean_weight"})
    )
    train = load(E / "training.json")
    assert t.tokens.sum() == train["tokens"] and len(t) == train["routes"]["EAFT"]
    assert np.sum(np.stack(t.bins), 0).tolist() == train["bins"]
    t["weight_sum"] = t.tokens * t.mean_weight
    t["uniform_ce"] = t.mean_weight * t.ce
    t["selection"] = t.weighted_ce - t.uniform_ce
    t["attenuation"] = t.uniform_ce - t.ce
    t["batch_group"] = ((t.batch - 251) // 50) * 50 + 251
    q = q.join(t)
    q["A_route"] = pd.Series(
        {
            i: v["action"]
            for b in range(251, 501)
            for i, v in load(A / f"formal/A/batches/{b:04}/metrics.json")[
                "visits"
            ].items()
        }
    )
    q["direct"] = q.tokens.notna()
    assert q.loc[q.direct, "stratum"].notna().all()
    for f, cols in [
        (
            "phase4a_supervision_predictability/question_level_features.csv",
            ["reference_nll", "overall_entropy"],
        ),
        (
            "phase5d_error_consistency/question_level_error_features.csv",
            ["I_pair", "H_parseable", "H_trunc"],
        ),
        (
            "expanded_characterization/recoverability_groups.csv",
            ["subgroup", "r_correct", "R_graded_draws"],
        ),
    ]:
        s = pd.read_csv(G / f, usecols=["id"] + cols).set_index(
            "id", verify_integrity=True
        )
        q = q.join(s)
    q["relation_pass"] = (
        q.r_correct.gt(0)
        .astype(float)
        .where(q.R_graded_draws.eq(8) & q.r_correct.notna())
    )
    q["outcome"] = np.select(
        [(q.A2 > 0) & (q.E2 == 0), (q.A2 == 0) & (q.E2 > 0), (q.A2 > 0) & (q.E2 > 0)],
        GROUPS[:3],
        default="neither",
    )
    q.loc[q[["A2", "E2"]].isna().any(axis=1), "outcome"] = "unknown"
    q["A_exclusive_observed"] = ((q.outcome == "A_only") & (q.C2 == 0)).where(
        q.C2.notna() & q.outcome.ne("unknown")
    )
    p = q[q.P & q.outcome.ne("unknown") & q.C2.notna()].copy()
    p["C_solved"] = p.C2 > 0
    p["A_one"] = p.A2.eq(1)
    p["E_one"] = p.E2.eq(1)
    save(
        "joint_routes",
        p.groupby(["outcome", "C_solved", "A_route", "direct"])
        .agg(
            n=("A2", "size"),
            A_one=("A_one", "sum"),
            E_one=("E_one", "sum"),
            A_correct=("A2", "sum"),
            E_correct=("E2", "sum"),
        )
        .reset_index(),
    )
    out = q[(q.P | q.direct)].copy()
    for j in range(10):
        out[f"bin_{j}"] = out.bins.map(
            lambda v: v[j] if isinstance(v, list) else np.nan
        )
    save("questions", out.drop(columns="bins").reset_index())
    return q


def limits(t):
    # Conservative outer bounds. Use bin supports, extrema and question sums.
    bins = np.stack(t.bins).astype(float)
    n = t.tokens.to_numpy()
    mu = t.mean_weight.to_numpy()
    low = np.maximum(np.arange(10) / 10, t.minimum.to_numpy()[:, None])
    high = np.minimum(np.arange(1, 11) / 10, t.maximum.to_numpy()[:, None])
    # Allow for reductions rounded to FP32. Use bin edges as closed bounds.
    low = np.maximum(0, low - 1e-6)
    high = np.minimum(1, high + 1e-6)
    lo2 = (bins * low**2).sum()
    hi2 = (bins * high**2).sum()
    mean = np.average(mu, weights=n)
    res = dict(
        token_sd=np.nan,
        sd_lower=np.sqrt(max(0, lo2 / n.sum() - (mean + 1e-6) ** 2)),
        sd_upper=np.sqrt(max(0, hi2 / n.sum() - max(0, mean - 1e-6) ** 2)),
    )
    for pct in [1, 5]:
        cut = pct / 100
        # h elements in the first bin below cut. Bound the feasible sum
        # from above and below for any such h, without imputing the weights.
        first = bins[:, 0]
        mn = (bins[:, 1:] * low[:, 1:]).sum(1)
        mx = (bins[:, 1:] * high[:, 1:]).sum(1)
        lo = np.where(t.minimum.to_numpy() < cut, 1.0, 0.0)
        hi = np.where(t.minimum.to_numpy() < cut, first, 0.0)
        lo = np.maximum(
            lo,
            np.ceil(
                (mn + first * cut - (mu + 1e-6) * n)
                / (cut - np.minimum(low[:, 0], cut - 1e-10))
            ),
        )
        hi = np.minimum(
            hi, np.floor((mx + first * 0.100001 - (mu - 1e-6) * n) / (0.100001 - cut))
        )
        assert (lo <= hi).all()
        res.update(
            {
                f"lt{pct:02}_pct": np.nan,
                f"lt{pct:02}_lower_pct": 100 * lo.sum() / n.sum(),
                f"lt{pct:02}_upper_pct": 100 * hi.sum() / n.sum(),
            }
        )
    return res


def strength(q):
    f = q[q.direct]
    rows = []
    ci = []
    hist = []
    groups = [("all", "all", f)]
    for col in ["stratum", "domain", "subgroup", "batch_group"]:
        groups.extend((col, str(name), t) for name, t in f.groupby(col))
    for split, name, t in groups:
        if split == "batch_group":
            name = str(int(float(name)))
        n = t.tokens.sum()
        b = np.stack(t.bins).sum(0)
        meta = dict(split=split, group=name)
        rec = dict(
            **meta,
            questions=len(t),
            tokens=n,
            weight_sum=t.weight_sum.sum(),
            token_mean=t.weight_sum.sum() / n,
            token_min=t.minimum.min(),
            token_max=t.maximum.max(),
            **limits(t),
            q_mean=t.mean_weight.mean(),
            q_sd=t.mean_weight.std(ddof=0),
            positive=int((t.selection > 0).sum()),
        )
        for j in range(10):
            hist.append(
                dict(
                    **meta,
                    lower=j / 10,
                    upper=(j + 1) / 10,
                    tokens=b[j],
                    pct=100 * b[j] / n,
                )
            )
        for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
            i = np.searchsorted(b.cumsum(), p * n / 100)
            rec.update(
                {
                    f"token_p{p:02}_lower": i / 10,
                    f"token_p{p:02}_upper": (i + 1) / 10,
                    f"q_p{p:02}": t.mean_weight.quantile(p / 100),
                }
            )
        for p in [1, 5, 10, 20, 50]:
            if p >= 10:
                rec[f"lt{p:02}_pct"] = 100 * b[: p // 10].sum() / n
            rec[f"q_lt{p:02}_pct"] = 100 * (t.mean_weight < p / 100).mean()
        losses = t[["ce", "uniform_ce", "weighted_ce", "attenuation", "selection"]]
        for key, w in [
            ("question", np.ones(len(t))),
            ("token", t.tokens),
            ("active", 1 / t.active),
        ]:
            agg = np.average(losses, axis=0, weights=w)
            rec.update({key + "_" + m: v for m, v in zip(losses, agg)})
            rec[key + "_uniform_ratio"] = agg[1] / agg[0]
            rec[key + "_eaft_ratio"] = agg[2] / agg[0]
        rows.append(rec)
        comparison(ci, meta, losses.assign(mean_weight=t.mean_weight))
    assert np.isclose(rows[0]["token_mean"], load(E / "training.json")["token_mean"])
    save("eaft_weights", rows)
    save("weight_histogram", hist)
    save("weight_intervals", ci)


def levels(v):
    return np.digitize(v, [1, 2, 4, 8])


def acquisition(q):
    p = q[q.P]
    pairs = []
    mat = []
    ci = []
    for sample in ["pair", "triple"]:
        for a, b in PAIRS:
            f = p.dropna(subset=[a, b] if sample == "pair" else ["A2", "C2", "E2"])
            x, y = f[a], f[b]
            both = (x > 0) & (y > 0)
            union = (x > 0) | (y > 0)
            meta = dict(sample=sample, first=a, second=b)
            rec = dict(
                **meta,
                n=len(f),
                both=both.sum(),
                only_first=((x > 0) & (y == 0)).sum(),
                only_second=((x == 0) & (y > 0)).sum(),
                neither=(~union).sum(),
                jaccard=both.sum() / union.sum(),
            )

            def stats(s):
                return pd.DataFrame(
                    dict(
                        avg=s / 8,
                        passed=(s > 0).astype(float),
                        once=(s == 1).astype(float),
                        repeat=(s >= 2).astype(float),
                        joint=s * (s - 1) / 56,
                    )
                )

            for side, v in [("first", x), ("second", y)]:
                rec.update(
                    {side + "_" + k: 100 * z for k, z in stats(v).mean().items()}
                )
                rec.update(
                    {
                        side + "_correct": int(v.sum()),
                        side + "_one": (v == 1).sum(),
                        side + "_ge2": (v >= 2).sum(),
                        side + "_solved": (v > 0).sum(),
                    }
                )
            delta = (stats(x) - stats(y)) * 100
            frame = delta.assign(both=both.astype(float), union=union.astype(float))
            boot = sample_means(frame)
            ratio = np.divide(
                boot[:, -2],
                boot[:, -1],
                out=np.full(NREP, np.nan),
                where=boot[:, -1] > 0,
            )
            rec["jaccard_lo"], rec["jaccard_hi"] = np.nanquantile(ratio, [0.025, 0.975])
            pairs.append(rec)
            for j, k in enumerate(delta.columns):
                lo, hi = interval(boot[:, j])
                ci.append(
                    dict(**meta, n=len(f), metric=k, pp=delta[k].mean(), lo=lo, hi=hi)
                )
            counts = np.bincount(levels(x) * 5 + levels(y), minlength=25).reshape(5, 5)
            assert counts.sum() == len(f)
            for label, row in zip(LEVELS, counts):
                mat.append(
                    dict(**meta, n=len(f), first_bin=label, **dict(zip(LEVELS, row)))
                )
    save("acquisition_pairs", pairs)
    save("acquisition_intervals", ci)
    save("acquisition_transitions", mat)


def features(q):
    f = q[q.direct & q.outcome.ne("unknown")]
    rows = []
    contrasts = []
    for scope, t in [
        ("P", f[f.P]),
        ("Zero", f[f.domain == "Zero"]),
        ("Mixed", f[f.domain == "Mixed"]),
    ]:
        for c in FEATS:
            samples = {}
            rng = np.random.default_rng(SEED)
            for group in GROUPS:
                a = t.loc[t.outcome == group, c]
                v = a.dropna()
                if len(v) >= 2:
                    samples[group] = sample_means(v, rng)
                lo, hi = (
                    interval(samples[group]) if group in samples else (np.nan, np.nan)
                )
                rows.append(
                    dict(
                        scope=scope,
                        outcome=group,
                        feature=c,
                        n=len(a),
                        valid=len(v),
                        missing=len(a) - len(v),
                        missing_pct=100 * a.isna().mean(),
                        mean=v.mean(),
                        median=v.median(),
                        lo=lo,
                        hi=hi,
                    )
                )
            for one, two in combinations(GROUPS, 2):
                x = t.loc[t.outcome == one, c].dropna()
                y = t.loc[t.outcome == two, c].dropna()
                lo, hi = (
                    interval(samples[one] - samples[two])
                    if one in samples and two in samples
                    else (np.nan, np.nan)
                )
                contrasts.append(
                    dict(
                        scope=scope,
                        first=one,
                        second=two,
                        feature=c,
                        n1=len(x),
                        n2=len(y),
                        diff=x.mean() - y.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    save("group_features", rows)
    save("feature_contrasts", contrasts)


def draw_data(q):
    cols = "id domain region checkpoint seed idx reward parse cap tokens".split()
    base = pd.read_csv(
        A / "sft_audit/draw_features.csv.gz", usecols=cols, low_memory=False
    )
    base = base[
        base.checkpoint.isin(["R1", "A2"])
        & base.domain.isin(["All-correct", "Mixed", "Omni"])
    ].copy()
    base.reward = pd.to_numeric(base.reward.replace({"True": 1, "False": 0}))
    rows = []
    for arm, folder in [("C2", C), ("E2", E)]:
        for dom in ["All-correct", "Mixed", "Omni"]:
            for file in sorted((folder / "evaluation" / arm / dom).glob("*.grades")):
                with (
                    file.open() as grades,
                    file.with_suffix(".jsonl").open() as metadata,
                ):
                    for line, other in zip(grades, metadata, strict=True):
                        v = json.loads(line)
                        r = json.loads(other)
                        assert (v["id"], v["sample_index"]) == (
                            r["id"],
                            r["sample_index"],
                        )
                        assert r["finish_reason"] in ["length", "stop"]
                        rows.append(
                            dict(
                                id=v["id"],
                                idx=v["sample_index"],
                                seed=r["seed"],
                                region=r["region"],
                                domain=dom,
                                checkpoint=arm,
                                reward=v["reward"],
                                parse=v["parseable"],
                                cap=r["finish_reason"] == "length",
                                tokens=r["output_tokens"],
                            )
                        )
    d = pd.concat([base, pd.DataFrame(rows)], ignore_index=True)
    d = d[d.id.isin(q.dropna(subset=ARMS).index)].copy()
    d.reward = d.reward.astype(int)
    assert d[["parse", "cap"]].isin([False, True]).all().all()
    assert not d.duplicated(["checkpoint", "id", "idx"]).any()
    assert d.groupby(["id", "seed", "idx"]).checkpoint.nunique().eq(4).all()
    for arm in ARMS:
        s = d[d.checkpoint == arm].groupby("id").reward.sum()
        assert s.eq(q.loc[s.index, arm]).all()
    return d


def retention(q):
    d = draw_data(q)
    states = []
    changes = []
    ci = []
    byq = []
    flows = []
    for domain, n, k in [
        ("All-correct", 500, 4),
        ("Mixed", 1000, 4),
        ("Omni", 88, 8),
        ("High", 40, 8),
    ]:
        ids = (
            d[(d.domain == "Omni") & (d.region == "high") & (d.checkpoint == "R1")].id
            if domain == "High"
            else d[d.domain == domain].id
        )
        t = d[d.id.isin(ids)]
        arms = {}
        metrics = {}
        for arm in ARMS:
            a = t[t.checkpoint == arm].set_index(["id", "seed", "idx"]).sort_index()
            assert len(a) == n * k and a.groupby(level="id").size().eq(k).all()
            good = a.reward.eq(1)
            parsed = a.parse.eq(True)
            cap = a.cap.eq(True)
            assert not (good & ~parsed).any()
            a["state"] = np.where(
                good, "correct", np.where(parsed, "wrong", "unparsed")
            )
            arms[arm] = a
            v = (
                pd.DataFrame(
                    dict(
                        correct=good,
                        wrong=~good & parsed,
                        unparsed=~parsed,
                        cap=cap,
                        cap_unparsed=cap & ~parsed,
                        length=a.tokens,
                    )
                )
                .groupby(level="id")
                .mean()
            )
            v["passed"] = v.correct.gt(0).astype(float)
            v["perfect"] = v.correct.eq(1).astype(float)
            metrics[arm] = v
            meta = dict(domain=domain, arm=arm, n=n, k=k, draws=n * k)
            rec = dict(**meta, length=v.length.mean())
            for j in [
                "correct",
                "wrong",
                "unparsed",
                "cap",
                "cap_unparsed",
                "passed",
                "perfect",
            ]:
                rec[j] = int(
                    round(v[j].sum() * (1 if j in ["passed", "perfect"] else k))
                )
                rec[j + "_pct"] = v[j].mean() * 100
            states.append(rec)
            byq.append(v.assign(domain=domain, arm=arm, k=k).reset_index())
        for start, end in [
            ("R1", "A2"),
            ("R1", "E2"),
            ("R1", "C2"),
            ("A2", "E2"),
            ("A2", "C2"),
            ("C2", "E2"),
        ]:
            a, b = arms[start], arms[end]
            assert a.index.equals(b.index)
            meta = dict(domain=domain, start=start, end=end)
            diff = metrics[end] - metrics[start]
            diff.loc[:, diff.columns != "length"] *= 100
            gain = (a.reward == 0) & (b.reward == 1)
            lost = (a.reward == 1) & (b.reward == 0)
            rec = dict(
                **meta,
                n=n,
                k=k,
                draws=n * k,
                gain=gain.sum(),
                lost=lost.sum(),
                net=gain.sum() - lost.sum(),
                lost_before_length=a.tokens[lost].mean(),
                lost_after_length=b.tokens[lost].mean(),
                gain_before_length=a.tokens[gain].mean(),
                gain_after_length=b.tokens[gain].mean(),
            )
            for key in ["wrong", "unparsed"]:
                g = gain & a.state.eq(key)
                lost_kind = lost & b.state.eq(key)
                rec["gain_" + key] = g.sum()
                rec["lost_" + key] = lost_kind.sum()
                rec["net_" + key] = g.sum() - lost_kind.sum()
                rec["gain_capped_" + key] = (g & a.cap.eq(True)).sum()
                rec["lost_capped_" + key] = (lost_kind & b.cap.eq(True)).sum()
                rec["R1_correct_gain_" + key] = (g & arms["R1"].reward.eq(1)).sum()
                diff["net_" + key] = (
                    100
                    * (g.astype(int) - lost_kind.astype(int)).groupby(level="id").mean()
                )
                diff["gain_" + key] = 100 * g.groupby(level="id").mean()
            for before in ["correct", "wrong", "unparsed"]:
                for after in ["correct", "wrong", "unparsed"]:
                    flows.append(
                        dict(
                            **meta,
                            before=before,
                            after=after,
                            count=((a.state == before) & (b.state == after)).sum(),
                        )
                    )
            assert (
                rec["net_wrong"] + rec["net_unparsed"]
                == rec["net"]
                == round(diff.correct.sum() * k / 100)
            )
            changes.append(rec)
            comparison(ci, meta, diff.loc[q.index[q.index.isin(diff.index)]])
    save("retention_states", states)
    save("forgetting", changes)
    save("retention_intervals", ci)
    save("retention_questions", pd.concat(byq))
    save("answer_transitions", flows)


if __name__ == "__main__":
    OUT = Path(sys.argv[1]).resolve()
    assert OUT.parent == ROOT and OUT.name.startswith("phase6b-mechanism-")
    q = inputs()
    strength(q)
    acquisition(q)
    features(q)
    retention(q)
