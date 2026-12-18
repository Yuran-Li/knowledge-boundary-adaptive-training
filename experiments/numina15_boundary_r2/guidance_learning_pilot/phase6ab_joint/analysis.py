"""Read existing independent grades only. No historical modules, models or graders."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

G = (
    Path(os.environ["KBAT_HISTORY"])
    / "experiments/numina15_boundary_r2/guidance_learning_pilot"
)
A = G / "phase5a_kbat"
C = G / "phase5b_no_sft"
D = G / "phase6a_guidance_credit"
E = Path(os.environ["KBAT_RUNS"]) / "e2-eaft-r2-20261217/outputs"
OUT = Path(sys.argv[1]).resolve()
assert OUT.parent == Path(os.environ["KBAT_RUNS"]).resolve() and OUT.name.startswith(
    "phase6ab-joint-"
)
TAGS = "Initial R1 A2 B2 C2 D2 E2".split()
R2 = TAGS[2:]
DOM = ["Zero", "Mixed", "All-correct", "Omni"]
K = dict(zip(DOM, [8, 4, 4, 8]), P=8, High=8, Numina=4)
PAIRS = [
    ("D2", "C2"),
    ("E2", "A2"),
    ("E2", "B2"),
    ("E2", "C2"),
    ("A2", "C2"),
    ("B2", "A2"),
]
STRATA = pd.read_csv(D / "strata_manifest.csv").set_index("id").stratum


def load(path):
    return json.loads(path.read_text())


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, float_format="%.10g")


def evaluation():
    df = pd.read_csv(
        A / "sft_audit/draw_features.csv.gz",
        usecols="id domain region checkpoint seed idx reward parse cap tokens".split(),
        low_memory=False,
    )
    df = df[df.checkpoint.isin(TAGS)].copy()
    df.reward = pd.to_numeric(df.reward.replace({"False": 0, "True": 1}))
    rows = []
    for root, tag in [(C, "C2"), (D, "D2"), (E, "E2")]:
        for domain in DOM:
            for path in sorted((root / "evaluation" / tag / domain).glob("*.jsonl")):
                with path.open() as f, path.with_suffix(".grades").open() as g:
                    for x, y in zip(f, g, strict=True):
                        r, v = json.loads(x), json.loads(y)
                        assert (r["id"], r["sample_index"]) == (
                            v["id"],
                            v["sample_index"],
                        )
                        rows.append(
                            dict(
                                id=r["id"],
                                checkpoint=tag,
                                domain=domain,
                                region=r["region"],
                                idx=r["sample_index"],
                                seed=r["seed"],
                                reward=v["reward"],
                                parse=v["parseable"],
                                cap=r["finish_reason"] == "length",
                                tokens=r["output_tokens"],
                            )
                        )
    df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    df.reward = df.reward.astype(float)
    assert df.reward.dropna().isin([0, 1]).all()
    assert df.groupby(["id", "seed", "idx"]).checkpoint.nunique().eq(7).all()
    assert len(df) == 75600 and not df.duplicated(["id", "idx", "checkpoint"]).any()
    save(
        "missing",
        df.assign(missing=df.reward.isna())
        .groupby(["checkpoint", "domain"])
        .agg(unknown=("missing", "sum"), draws=("id", "size"))
        .reset_index(),
    )
    return df


def tables(df):
    q = {}
    order = [x["id"] for x in load(E / "questions.json")]
    for domain, k in K.items():
        if domain == "P":
            q[domain] = q["Zero"].loc[
                lambda t: t.index.isin(STRATA[STRATA == "P"].index)
            ]
            continue
        if domain == "High":
            ids = df[
                (df.domain == "Omni") & (df.region == "high") & (df.checkpoint == "R1")
            ].id
            q[domain] = q["Omni"].loc[lambda t: t.index.isin(ids)]
            continue
        part = (
            df[(df.domain != "Omni") & (df.idx < 4)]
            if domain == "Numina"
            else df[df.domain == domain]
        )
        t = part.groupby(["id", "checkpoint"]).reward.sum(min_count=k).unstack()[TAGS]
        q[domain] = t.reindex([i for i in order if i in t.index])
    assert len(q["High"]) == 40 and len(q["P"]) == 402
    assert q["P"][["Initial", "R1"]].eq(0).all().all()
    return q


def values(s, k, metric):
    if metric == "avg":
        return s / k
    if metric == "joint":
        return s * (s - 1) / (k * (k - 1))
    cutoff = {"pass": 1, "ge2": 2, "ge4": 4, "perfect": k}[metric]
    return (s >= cutoff).astype(float)


def boot(x):
    rng = np.random.default_rng(42)
    x = np.asarray(x, float)
    draws = np.concatenate(
        [x[rng.integers(len(x), size=(250, len(x)))].mean(1) for _ in range(40)]
    )
    return np.quantile(draws, [0.025, 0.975])


def frozen():
    # Preserve the exact bootstrap draws of the two frozen reports.
    ref = {}
    for r in load(E / "paired.json"):
        ref["E2", r["control"], r["domain"], r["metric"]] = (
            r["n"],
            r["pp"],
            r["lo"],
            r["hi"],
        )
    for path in ["results.csv", "stratified_results.csv"]:
        for _, r in pd.read_csv(D / path).iterrows():
            for label, key in [("avg", "avg"), ("passed", "pass"), ("repeat", "joint")]:
                ref["D2", "C2", r.scope, key] = tuple(
                    r[label + "_" + col]
                    for col in ("paired_n", "delta_pp", "lo_pp", "hi_pp")
                )
    return ref


REF = frozen()


def pair(t, x, y, d, m, subset):
    a = 100 * values(t[x], K.get(d, 8), m)
    b = 100 * values(t[y], K.get(d, 8), m)
    diff = a - b
    orig = REF.get((x, y, d, m))
    if orig and orig[0] == len(t):
        assert np.isclose(diff.mean(), orig[1])
        lo, hi = orig[2:]
        source = "frozen"
    else:
        lo, hi = boot(diff)
        source = "joint"
    return dict(
        sample=subset,
        arm=x,
        baseline=y,
        domain=d,
        metric=m,
        n=len(t),
        arm_pct=a.mean(),
        baseline_pct=b.mean(),
        pp=diff.mean(),
        lo=lo,
        hi=hi,
        source=source,
    )


def performance(q):
    cols = [
        ("Zero", "avg"),
        ("Zero", "pass"),
        ("Mixed", "avg"),
        ("All-correct", "avg"),
        ("Numina", "avg"),
        ("Omni", "avg"),
        ("Omni", "pass"),
        ("High", "avg"),
        ("P", "avg"),
        ("P", "pass"),
    ]
    overall = []
    for tag in TAGS:
        row = dict(arm=tag)
        for d, m in cols:
            t = q[d].dropna()
            row[d + "_" + m] = 100 * values(t[tag], K[d], m).mean()
            row[d + "_n"] = len(t)
        overall.append(row)
    save("overall_performance", overall)
    perf = pd.DataFrame(overall).set_index("arm").filter(regex="_(avg|pass)$")
    changes = []
    for base in ["Initial", "R1"]:
        changes.extend(
            dict(arm=i, baseline=base, **(v - perf.loc[base]).to_dict())
            for i, v in perf.iterrows()
        )
    save("performance_change", changes)
    pairs = []
    for x, y in PAIRS + [(t, "R1") for t in R2]:
        for d, m in cols + [
            (d, m) for d in ["Zero", "P"] for m in ("ge2", "ge4", "joint")
        ]:
            t = q[d].dropna()
            pairs.append(pair(t, x, y, d, m, "common"))
            both = q[d][[x, y]].dropna()
            if len(t) == len(both):
                pairs.append(dict(pairs[-1], sample="max_pair"))
            else:
                pairs.append(pair(both, x, y, d, m, "max_pair"))
    save("paired_comparisons", pairs)
    rows = []
    for d in ["Zero", "P"]:
        for scope, tags in [
            ("common", TAGS),
            ("ABCE", ["A2", "B2", "C2", "E2"]),
            ("all_available", None),
        ]:
            for tag in tags or R2:
                t = q[d].dropna(subset=tags or [tag, "Initial", "R1"])
                s = t[tag]
                start = t.R1 == 0
                fresh = t.Initial == 0
                rows.append(
                    dict(
                        sample=scope,
                        domain=d,
                        arm=tag,
                        n=len(t),
                        correct=int(s.sum()),
                        solved=int(s.gt(0).sum()),
                        R1_zero=start.sum(),
                        new_vs_R1=(start & s.gt(0)).sum(),
                        Initial_zero=fresh.sum(),
                        new_vs_Initial=(fresh & s.gt(0)).sum(),
                        both_zero=(start & fresh).sum(),
                        new_vs_both=(start & fresh & s.gt(0)).sum(),
                        **{
                            m: 100 * values(s, 8, m).mean()
                            for m in ["avg", "pass", "ge2", "ge4", "perfect", "joint"]
                        },
                    )
                )
    save("acquisition_retention", rows)
    overlaps = []
    for tag in ["A2", "B2", "C2"]:
        t = q["P"][[tag, "E2"]].dropna()
        x, y = t[tag].gt(0), t.E2.gt(0)
        overlaps.append(
            dict(
                baseline=tag,
                n=len(t),
                both=(x & y).sum(),
                base_only=(x & ~y).sum(),
                E2_only=(~x & y).sum(),
                neither=(~x & ~y).sum(),
            )
        )
    save("overlap", overlaps)


def transitions(df, q):
    results = []
    for d in DOM + ["High"]:
        k = K[d]
        t = q[d].dropna()
        base = t.R1
        frame = (
            df[df.id.isin(t.index)].set_index(["checkpoint", "id", "idx"]).sort_index()
        )
        a = frame.loc["R1"]
        for tag in R2:
            b = frame.loc[tag]
            assert (
                len(b) == k * len(t) and a.seed.equals(b.seed) and b.parse.notna().all()
            )
            s = t[tag]
            lost = a.reward.eq(1) & b.reward.eq(0)
            gain = b.reward.eq(1) & a.reward.eq(0)
            parsed = b.parse.eq(True)
            cap = b.cap.eq(True)
            netp = (lost & parsed).sum() - (gain & a.parse.eq(True)).sum()
            stable = (base > 0) & (s > 0)
            results.append(
                dict(
                    domain=d,
                    arm=tag,
                    k=k,
                    n=len(t),
                    R1_zero=(base == 0).sum(),
                    zero_success=((base == 0) & (s > 0)).sum(),
                    zero_one=((base == 0) & (s == 1)).sum(),
                    zero_repeat=((base == 0) & (s >= 2)).sum(),
                    R1_success=(base > 0).sum(),
                    stronger=((base > 0) & (s > base)).sum(),
                    regressed=((base > 0) & (s == 0)).sum(),
                    success_kept=stable.sum(),
                    keep_pct=100 * stable.sum() / (base > 0).sum(),
                    R1_perfect=(base == k).sum(),
                    lost_perfect=((base == k) & (s < k)).sum(),
                    perfect_kept=((base == k) & (s == k)).sum(),
                    perfect_keep_pct=100
                    * ((base == k) & (s == k)).sum()
                    / max(1, (base == k).sum())
                    if (base == k).any()
                    else np.nan,
                    R1_avg=100 * base.mean() / k,
                    avg=100 * s.mean() / k,
                    delta_pp=100 * (s - base).mean() / k,
                    lost=lost.sum(),
                    gained=gain.sum(),
                    net_loss=lost.sum() - gain.sum(),
                    lost_cap_parsed=(lost & cap & parsed).sum(),
                    lost_cap_unparsed=(lost & cap & ~parsed).sum(),
                    lost_stop_parsed=(lost & ~cap & parsed).sum(),
                    lost_stop_unparsed=(lost & ~cap & ~parsed).sum(),
                    gained_from_parsed=(gain & a.parse.eq(True)).sum(),
                    gained_from_unparsed=(gain & a.parse.eq(False)).sum(),
                    net_parsed=netp,
                    net_unparsed=lost.sum() - gain.sum() - netp,
                    lost_before_tokens=a.tokens[lost].mean(),
                    lost_after_tokens=b.tokens[lost].mean(),
                    R1_length=a.tokens.mean(),
                    length=b.tokens.mean(),
                    R1_cap=100 * a.cap.mean(),
                    cap=100 * b.cap.mean(),
                    R1_parse=100 * a.parse.eq(True).mean(),
                    parse=100 * parsed.mean(),
                    R1_repeat=100 * values(base, k, "joint").mean(),
                    repeat=100 * values(s, k, "joint").mean(),
                    repeat_change=100
                    * (values(s, k, "joint") - values(base, k, "joint")).mean(),
                    R1_ge2=100 * (base >= 2).mean(),
                    ge2=100 * (s >= 2).mean(),
                    repeat_lost=((base >= 2) & (s < 2)).sum(),
                )
            )
    save("transition_analysis", results)


def d2():
    t = (
        pd.read_csv(D / "paired_questions.csv")
        .query("scope=='Primary'")
        .set_index("id")
    )
    t["C2"] = t.C2_correct
    t["D2"] = t.D2_correct
    assert len(t) == 570 and t[["C2", "D2"]].notna().all().all() and t.k.eq(8).all()
    rows = []
    for d, f in [
        ("Primary", t),
        ("P", t[t.stratum == "P"]),
        ("R", t[t.stratum == "R"]),
    ]:
        for m in ["avg", "pass", "ge2", "ge4", "perfect", "joint"]:
            rows.append(
                dict(
                    **pair(f, "D2", "C2", d, m, "frozen_cohort"),
                    **{tag + "_correct": int(f[tag].sum()) for tag in ["D2", "C2"]},
                    **{
                        tag + "_solved": int((f[tag] > 0).sum()) for tag in ["D2", "C2"]
                    },
                )
            )
    save("consolidation", rows)
    original = pd.read_csv(D / "stratum_contrasts.csv")
    extra = []
    for m in ("ge2", "ge4", "perfect"):
        rng = np.random.default_rng(42)

        def within(f):
            v = (values(f.D2, 8, m) - values(f.C2, 8, m)).to_numpy() * 100
            return v.mean(), v[rng.integers(len(v), size=(10000, len(v)))].mean(1)

        p, dp = within(t[t.stratum == "P"])
        r, dr = within(t[t.stratum == "R"])
        lo, hi = np.quantile(dp - dr, [0.025, 0.975])
        extra.append(
            dict(
                metric=m,
                contrast="(D2-C2)_P - (D2-C2)_R",
                P_paired_n=402,
                R_paired_n=168,
                P_delta_pp=p,
                R_delta_pp=r,
                difference_pp=p - r,
                lo_pp=lo,
                hi_pp=hi,
            )
        )
    save("stratum_contrasts", pd.concat([original, pd.DataFrame(extra)]))
    mixed = []
    for name, cond in [
        ("own", None),
        ("both", t.C2_trigger & t.D2_trigger),
        ("C2_only", t.C2_trigger & ~t.D2_trigger),
        ("D2_only", ~t.C2_trigger & t.D2_trigger),
        ("any", t.C2_trigger | t.D2_trigger),
    ]:
        for tag in ["C2", "D2"]:
            f = t[t[tag + "_trigger"] if cond is None else cond]
            for group in ["Primary", "P", "R"]:
                s = f[tag] if group == "Primary" else f.loc[f.stratum == group, tag]
                hist = np.histogram(s, bins=[0, 1, 2, 4, 8, 9])[0]
                mixed.append(
                    dict(
                        selection=name,
                        group=group,
                        arm=tag,
                        n=len(s),
                        avg=s.mean() * 12.5,
                        **dict(
                            zip(
                                ["zero", "one", "two_three", "four_seven", "eight"],
                                hist,
                            )
                        ),
                    )
                )
    save("mixed_followup", mixed)


if __name__ == "__main__":
    df = evaluation()
    q = tables(df)
    save("zero_counts", q["Zero"].reset_index())
    performance(q)
    transitions(df, q)
    d2()
