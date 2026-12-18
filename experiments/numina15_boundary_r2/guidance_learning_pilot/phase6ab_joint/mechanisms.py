"""CPU only. Analyze stored log probabilities and IDs, never execute a model."""

import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from analysis import OUT, STRATA, A, D, E, G, boot, load, save
from tokenizers import Tokenizer


def summary(x):
    x = np.asarray(x, float)
    return dict(
        n=len(x),
        mean=x.mean(),
        sd=x.std(),
        minimum=x.min(),
        maximum=x.max(),
        **{f"p{q}": np.percentile(x, q) for q in [10, 25, 50, 75, 90, 95, 99]},
    )


def guidance():
    tok = Tokenizer.from_file(str(Path(os.environ["KBAT_MODEL"]) / "tokenizer.json"))

    @lru_cache(None)
    def category(i):
        x = tok.decode([i], skip_special_tokens=False)
        if re.search(r"\d", x):
            return "digit"
        if re.search(r"\\[A-Za-z]+|[-+*=<>/^_{}$%×÷±√≤≥∑∫]", x):
            return "math_marker"
        if not x.strip() or "\n" in x or re.search(r"[#\x60|]", x):
            return "format"
        if x.strip().isalpha():
            return "letters"
        return "other"

    responses = []
    frames = []
    for path in sorted((D / "formal/D/batches").glob("*/credit-*.json")):
        roll = load(path.with_name(path.name.replace("credit", "roll")))
        for v in load(path):
            i = v["id"]
            rec = dict(
                id=i,
                stratum=STRATA[i],
                sample=v["sample"],
                tokens=v["tokens"],
                eligible=v["eligible"],
                changed=v["changed"],
                reason=v["reason"] or "nonconstant",
                sd=np.std(v["weights"]),
                mad=np.mean(np.abs(np.array(v["weights"]) - 1)),
            )
            if v["eligible"]:
                y = roll["responses"][roll["seeds"].index(v["seed"])]["token_ids"]
                n = v["cut"]
                assert n == v["eligible"]
                w = np.array(v["weights"][:n])
                dt = np.array(v["h_logp"][:n]) - v["p_logp"][:n]
                rec.update(
                    sd_eligible=w.std(),
                    mad_eligible=np.abs(w - 1).mean(),
                    positive=(dt > 0).sum(),
                    saturated=(dt >= 1).sum(),
                )
                frames.append(
                    pd.DataFrame(dict(d=dt, w=w, kind=[category(t) for t in y[:n]]))
                )
            responses.append(rec)
    resp = pd.DataFrame(responses)
    tokens = pd.concat(frames, ignore_index=True)
    assert len(tokens) == 641152 and len(resp) == 261
    save("guidance_responses", resp)
    rows = []
    for key, x in [
        ("d", tokens.d),
        ("weight", tokens.w),
        ("abs_deviation", abs(tokens.w - 1)),
        ("response_sd", resp.sd),
        ("eligible_sd", resp.sd_eligible.dropna()),
        ("eligible_mad", resp.mad_eligible.dropna()),
    ]:
        rows.append(dict(section="distribution", item=key, **summary(x)))
    high = tokens.w.ge(1.5)
    for name, t in tokens.groupby("kind", sort=True):
        rows.append(
            dict(
                section="category",
                item=name,
                n=len(t),
                mean=t.w.mean(),
                high=int(high.loc[t.index].sum()),
                high_rate=100 * high.loc[t.index].mean(),
                high_share=100 * high.loc[t.index].sum() / high.sum(),
                pool_share=100 * len(t) / len(tokens),
            )
        )
    for name, mask in [
        ("d>0", tokens.d > 0),
        ("d>=1", tokens.d >= 1),
        ("w!=1", tokens.w != 1),
        ("w>=1.5", high),
    ]:
        rows.append(
            dict(
                section="token_rate",
                item=name,
                n=len(mask),
                count=mask.sum(),
                pct=100 * mask.mean(),
            )
        )
    for col in ["sd", "sd_eligible"]:
        for cutoff in [0, 0.01, 0.05, 0.10]:
            x = resp[col].dropna()
            rows.append(
                dict(
                    section="near_uniform",
                    item=f"{col}<={cutoff}",
                    n=len(x),
                    count=(x <= cutoff).sum(),
                    pct=100 * (x <= cutoff).mean(),
                )
            )
    for name, n in [("Primary", 570), ("P", 402), ("R", 168), ("All", 2000)]:
        f = resp if name in ("Primary", "All") else resp[resp.stratum == name]
        rows.append(
            dict(
                section="coverage",
                item=name,
                n=n,
                eligible_questions=min(n, 570),
                mixed=f.id.nunique(),
                attempts=len(f),
                weighted_questions=f.loc[f.changed, "id"].nunique(),
                weighted_responses=f.changed.sum(),
                tokens=f.eligible.sum(),
                positive=f.positive.sum(),
                fallback=(~f.changed).sum(),
                pct=100 * f.loc[f.changed, "id"].nunique() / n,
            )
        )
    save("guidance_credit_analysis", rows)
    hist = []
    for label, x, bins in [
        ("d", tokens.d, np.linspace(-2, 2, 81)),
        ("weight", tokens.w, np.linspace(0.5, 2, 76)),
    ]:
        counts, edges = np.histogram(np.clip(x, bins[0], bins[-1]), bins)
        hist.extend(
            dict(item=label, left=lower, right=r, count=c, pct=100 * c / len(x))
            for lower, r, c in zip(edges[:-1], edges[1:], counts)
        )
    save("guidance_histogram", hist)


def gradients():
    stats = []
    data = []
    aset = set()
    for tag, folder in [("A2", A), ("E2", E)]:
        for i in range(251, 501):
            v = load(folder / f"formal/{tag[0]}/batches/{i:04}/metrics.json")
            active = sum(a["action"] != "SKIP" for a in v["visits"].values())
            stats.append(
                dict(
                    arm=tag,
                    batch=i,
                    grad=v["grad_norm"],
                    clip=v["grad_norm"] > 1,
                    diag_sft=v["grad_by_objective"].get("SFT"),
                    sft=sum(a["action"] == "SFT" for a in v["visits"].values()),
                )
            )
            if tag == "A2":
                aset.update(i for i, r in v["visits"].items() if r["action"] == "SFT")
            if tag == "E2":
                for key, row in v["eaft"].items():
                    data.append(dict(id=key, batch=i, active=active, **row))
    save("batch_gradients", stats)
    return pd.DataFrame(data).set_index("id"), aset


def eaft():
    t, aset = gradients()
    assert len(t) == 456 and t.index.is_unique and t.index.isin(STRATA.index).all()
    t["stratum"] = STRATA
    t["ratio"] = t.weighted_ce / t.ce
    t["uniform_proxy"] = t["mean"] * t.ce
    t["covariance"] = t.weighted_ce - t.uniform_proxy
    t["phase"] = ((t.batch - 251) // 50) + 1
    rows = []
    bins = np.array(t.bins.to_list()).sum(0)
    assert bins.tolist() == load(E / "training.json")["bins"]
    for name, f in [("all", t), *t.groupby("stratum"), *t.groupby("phase")]:
        w = f.tokens
        rows.append(
            dict(
                section="intensity",
                item=name,
                n=len(f),
                tokens=w.sum(),
                token_mean=np.average(f["mean"], weights=w),
                question_mean=f["mean"].mean(),
                ce=f.ce.mean(),
                weighted=f.weighted_ce.mean(),
                ratio=f.weighted_ce.sum() / f.ce.sum(),
                pooled_ce=np.average(f.ce, weights=w),
                pooled_weighted=np.average(f.weighted_ce, weights=w),
                pooled_ratio=np.average(f.weighted_ce, weights=w)
                / np.average(f.ce, weights=w),
                active_ratio=(f.weighted_ce / f.active).sum() / (f.ce / f.active).sum(),
                uniform_proxy=f.uniform_proxy.mean(),
                covariance=f.covariance.mean(),
                positive_cov=(f.covariance > 0).sum(),
            )
        )
    for c in ["mean", "ce", "weighted_ce", "ratio", "tokens", "covariance"]:
        rows.append(dict(section="question", item=c, **summary(t[c])))
    for lower, r in [(0, 1), (1, 3), (3, 5), (5, 8), (8, 10)]:
        rows.append(
            dict(
                section="token_bins",
                item=f"{lower / 10:.1f}-{r / 10:.1f}",
                n=bins[lower:r].sum(),
                pct=100 * bins[lower:r].sum() / bins.sum(),
            )
        )
    for q in [10, 25, 50, 75, 90, 95, 99]:
        k = np.searchsorted(np.cumsum(bins), bins.sum() * q / 100)
        rows.append(
            dict(
                section="token_quantile_interval",
                item=f"p{q}",
                left=k / 10,
                right=(k + 1) / 10,
            )
        )
    for tag, f in pd.read_csv(OUT / "batch_gradients.csv").groupby("arm"):
        for label, u in [
            ("all", f),
            ("direct", f[f.sft > 0]),
            ("no_direct", f[f.sft == 0]),
        ]:
            rows.append(
                dict(
                    section="grad",
                    item=tag + "_" + label,
                    **summary(u.grad),
                    clipped=u["clip"].sum(),
                    pct=100 * u["clip"].mean(),
                )
            )
        rows.append(
            dict(
                section="grad",
                item=tag + "_SFT_diagnostic",
                **summary(f.diag_sft.dropna()),
            )
        )
    save("eaft_weight_analysis", rows)
    t["A_direct"] = t.index.isin(aset)
    rel = pd.read_csv(
        G / "expanded_characterization/recoverability_groups.csv"
    ).set_index("id")
    features = pd.read_csv(
        G / "phase4a_supervision_predictability/question_level_features.csv"
    ).set_index("id")
    t = t.join(rel[["subgroup"]]).join(
        features[["reference_nll", "overall_entropy", "early_entropy"]]
    )
    t = t.join(pd.read_csv(OUT / "zero_counts.csv").set_index("id")[["A2", "E2", "C2"]])
    t.loc[t.A_direct, "quartile"] = pd.qcut(
        t.loc[t.A_direct, "mean"], 4, labels=["Q1", "Q2", "Q3", "Q4"]
    ).astype(str)
    t["relation"] = t.subgroup.fillna("outside_zero")
    save("eaft_questions", t.drop(columns=["bins"]).reset_index())
    groups = []

    def group(kind, name, f):
        u = f.dropna(subset=["A2", "E2", "C2"])
        if len(u) and kind != "success":
            delta = (u.A2 - u.E2) * 12.5
            iv = boot(delta)
        else:
            iv = [np.nan] * 2
        groups.append(
            dict(
                group=kind,
                label=name,
                n=len(f),
                zero=f.subgroup.notna().sum(),
                n8=len(u),
                P=(f.stratum == "P").sum(),
                R=(f.stratum == "R").sum(),
                weight_min=f["mean"].min(),
                weight_max=f["mean"].max(),
                weight=f["mean"].mean(),
                length=f.tokens.mean(),
                ce=f.ce.mean(),
                weighted_ce=f.weighted_ce.mean(),
                features=f.reference_nll.count(),
                nll=f.reference_nll.mean(),
                entropy=f.overall_entropy.mean(),
                early_entropy=f.early_entropy.mean(),
                A2=u.A2.mean() * 12.5,
                E2=u.E2.mean() * 12.5,
                C2=u.C2.mean() * 12.5,
                A_minus_E=(u.A2 - u.E2).mean() * 12.5,
                lo=iv[0],
                hi=iv[1],
                A_only=((u.A2 > 0) & (u.E2 == 0)).sum(),
                E_only=((u.E2 > 0) & (u.A2 == 0)).sum(),
                both=((u.A2 > 0) & (u.E2 > 0)).sum(),
            )
        )

    both = t[t.A_direct]
    group("joint", "all", both)
    for name, f in both.groupby("quartile"):
        group("quartile", name, f)
        group("quartile_P", name, f[f.stratum == "P"])
    for name, f in both.groupby("relation"):
        group("relation", name, f)
    for name, f in both.groupby("stratum"):
        group("boundary", name, f)
    for label, idx in [
        ("A_only", (both.A2 > 0) & (both.E2 == 0)),
        ("E_only", (both.E2 > 0) & (both.A2 == 0)),
        ("neither", (both.A2 == 0) & (both.E2 == 0)),
        ("both", (both.A2 > 0) & (both.E2 > 0)),
    ]:
        group("success", label, both[idx])
    save("subgroup_analysis", groups)


if __name__ == "__main__":
    eaft()
    guidance()


def fixed_boundary():
    # All P questions, including those that never triggered either intervention.
    s = pd.read_csv(OUT / "zero_counts.csv").set_index("id")
    rel = pd.read_csv(
        G / "expanded_characterization/recoverability_groups.csv"
    ).set_index("id")
    p = s.loc[STRATA[STRATA == "P"].index].dropna().join(rel[["group"]])
    rows = []
    for x, y in [("E2", "A2"), ("A2", "C2"), ("D2", "C2")]:
        for label in ["avg", "pass"]:
            vectors = {}
            for name, f in p.groupby("group"):
                a, b = (
                    f[k].to_numpy() / 8
                    if label == "avg"
                    else (f[k].to_numpy() > 0).astype(float)
                    for k in [x, y]
                )
                v = 100 * (a - b)
                vectors[name] = v
                lo, hi = boot(v)
                rows.append(
                    dict(
                        arm=x,
                        baseline=y,
                        metric=label,
                        relation=name,
                        n=len(f),
                        x_pct=a.mean() * 100,
                        y_pct=b.mean() * 100,
                        pp=v.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
            rng = np.random.default_rng(42)
            b, c = vectors["B"], vectors["C"]

            def draws(arr):
                return arr[rng.integers(len(arr), size=(10000, len(arr)))].mean(1)

            lo, hi = np.quantile(draws(b) - draws(c), [0.025, 0.975])
            rows.append(
                dict(
                    arm=x,
                    baseline=y,
                    metric=label,
                    relation="B-C",
                    n=len(b) + len(c),
                    pp=b.mean() - c.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    save("relation_interaction", rows)


if __name__ == "__main__":
    fixed_boundary()
