"""Render the interpretation of the specific, frozen E2 run from its diagnostic tables."""

import json
import platform
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

dest = Path(sys.argv[1])
src = Path(__file__).parent


def read(name):
    return pd.read_csv(dest / (name + ".csv"))


def fmt(v, p=3):
    if pd.isna(v):
        return "—"
    return f"{v:.{p}f}" if isinstance(v, float) else str(v)


def md(head, rows):
    cols = head.split()

    def line(v):
        v = list(v)
        assert len(v) == len(cols)
        return "| " + " | ".join(v) + " |"

    return "\n".join([line(cols), line(["---"] * len(cols))] + [line(r) for r in rows])


def table(t, cols, head, p=3):
    return md(
        head,
        [
            [fmt(v, p) for v in r]
            for r in t[cols.split()].itertuples(index=False, name=None)
        ],
    )


def iv(r, k, p=3):
    return f"{fmt(r[k], p)} [{fmt(r.lo, p)}, {fmt(r.hi, p)}]"


def render():
    out = {}
    t = read("eaft_weights")
    t.loc[t.split == "batch_group", "group"] = t[t.split == "batch_group"].group.map(
        lambda v: f"{v}–{int(v) + 49}"
    )
    out["strength"] = table(
        t,
        "split group questions tokens token_mean q_mean q_sd q_p50 lt10_pct question_ce question_uniform_ce question_weighted_ce question_selection",
        "分层 组 n token数 token均权 题均权 题间SD 题中位 w＜0.1占比% 普通 均匀 EAFT 选择项",
        4,
    )
    p = read("acquisition_pairs")
    out["overlap"] = md(
        "题集 比较 n 均成功 仅前 仅后 均无 Jaccard 95%区间",
        [
            [
                r["sample"],
                r["first"] + " / " + r["second"],
                *[
                    str(r[k])
                    for k in ["n", "both", "only_first", "only_second", "neither"]
                ],
                fmt(r.jaccard),
                f"[{r.jaccard_lo:.3f}, {r.jaccard_hi:.3f}]",
            ]
            for _, r in p.iterrows()
        ],
    )
    stats = []
    for _, r in p[p["sample"] == "pair"].iterrows():
        for side in ["first", "second"]:
            stats.append(
                [r["first"] + " / " + r["second"], r[side], str(r.n)]
                + [
                    fmt(r[side + "_" + k])
                    for k in [
                        "correct",
                        "one",
                        "ge2",
                        "solved",
                        "passed",
                        "avg",
                        "joint",
                    ]
                ]
            )
    out["acq"] = md("比较 方法 n 正确次 恰1题 ≥2题 成功题 Pass% Avg% 双中%", stats)
    for name, source, cols, head, keys, est in [
        (
            "acq_ci",
            "acquisition_intervals",
            ["first", "second"],
            "前 后 Avg Pass 恰一次 至少两次 双中",
            ["avg", "passed", "once", "repeat", "joint"],
            "pp",
        ),
        (
            "ret_ci",
            "retention_intervals",
            ["domain"],
            "域 正确 净可解 净不可解 Pass 全对",
            ["correct", "net_wrong", "net_unparsed", "passed", "perfect"],
            "estimate",
        ),
    ]:
        s = read(source)
        s = (
            s[s["sample"] == "pair"]
            if name == "acq_ci"
            else s[(s.start == "A2") & (s.end == "E2")]
        )
        rows = []
        for idx, sub in s.groupby(cols, sort=False):
            f = sub.set_index("metric")
            rows.append([*idx] + [iv(f.loc[k], est, 3) for k in keys])
        out[name] = md(head, rows)
    features = read("group_features")
    cont = read("feature_contrasts")
    for scope in ["P", "Zero", "Mixed"]:
        data = features[features.scope == scope]
        contrasts = cont[
            (cont.scope == scope)
            & (cont["first"] == "A_only")
            & (cont.second == "E_only")
        ].set_index("feature")
        rows = []
        for key, f in data.groupby("feature", sort=False):
            row = [key]
            for _, r in f.iterrows():
                row.append(f"{fmt(r['mean'])} ({r.valid}/{r.n}, {r.missing_pct:.0f}%)")
            row.append(
                iv(contrasts.loc[key], "diff")
                if contrasts.loc[key, "n1"] and contrasts.loc[key, "n2"]
                else "—"
            )
            rows.append(row)
        out[scope] = md("变量 仅A 仅E 均成功 均未成功 仅A减仅E[95%区间]", rows)
    s = read("retention_states")
    out["ret"] = table(
        s,
        "domain arm n draws correct wrong unparsed cap cap_unparsed length correct_pct passed_pct perfect_pct",
        "域 臂 n 回答 正确 可解错 不可解 截断 截且未解 长度 Avg% Pass% 全对%",
        2,
    )
    f = read("forgetting")
    out["loss"] = table(
        f[f.start == "R1"],
        "domain end gain lost net net_wrong net_unparsed",
        "域 R2 错转对 对转错 净正确 净可解 净不可解",
    )
    out["recover"] = table(
        f[(f.start == "A2") & (f.end == "E2")],
        "domain gain_wrong gain_unparsed gain lost_wrong lost_unparsed lost net_wrong net_unparsed net R1_correct_gain_wrong R1_correct_gain_unparsed",
        "域 可解转正 未解转正 增益 正转可解 正转未解 损失 净可解 净未解 净正确 R1对且可解转正 R1对且未解转正",
    )
    text = (src / "report_template.md").read_text()
    for key, v in out.items():
        assert "{{" + key + "}}" in text
        text = text.replace("{{" + key + "}}", v)
    assert "{{" not in text
    (dest / "REPORT.md").write_text(text)
    (dest / "EXECUTIVE_SUMMARY.md").write_text((src / "summary.md").read_text())
    (dest / "analysis.json").write_text(
        json.dumps(
            dict(
                exploratory=True,
                run="e2-eaft-r2-20261217",
                seed=42,
                repetitions=10000,
                python=platform.python_version(),
                numpy=np.__version__,
                pandas=pd.__version__,
                matplotlib=matplotlib.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    render()
