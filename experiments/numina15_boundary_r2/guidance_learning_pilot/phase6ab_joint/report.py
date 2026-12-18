"""Render the joint report for the specified frozen pair. Prose is specific to these runs."""

import json
import platform
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import tokenizers
from analysis import OUT, PAIRS, STRATA, D, E, load, save


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def table(frame, fields, headers=None, precision=2):
    columns = fields.split()
    heads = headers.split() if headers else columns
    assert len(heads) == len(columns), heads

    def cell(key, v):
        if pd.isna(v):
            return "—"
        if key in {"n", "tokens", "clipped", "high", "A_only", "E_only"}:
            return f"{int(v):,}"
        if isinstance(v, (np.floating, float)):
            return f"{v:.{precision}f}"
        return str(v)

    def line(vals):
        return "| " + " | ".join(vals) + " |"

    return "\n".join(
        [line(heads), line(["---"] * len(heads))]
        + [
            line(map(cell, columns, r))
            for r in frame[columns].itertuples(index=False, name=None)
        ]
    )


def split_p():
    p = (
        read("zero_counts")
        .set_index("id")
        .loc[STRATA[STRATA == "P"].index, ["A2", "E2"]]
        .dropna()
    )
    direct = read("eaft_questions")
    both = p.index.isin(direct.loc[direct.A_direct, "id"])
    assert len(p) == 400 and both.sum() == 355
    rows = []
    for label, f in [("both_direct", p[both]), ("other", p[~both]), ("all", p)]:
        rows.append(
            dict(
                group=label,
                n=len(f),
                a_correct=int(f.A2.sum()),
                e_correct=int(f.E2.sum()),
                a_solved=int((f.A2 > 0).sum()),
                e_solved=int((f.E2 > 0).sum()),
            )
        )
    save("p_supervision_overlap", rows)
    return pd.DataFrame(rows)


def render():
    t = {}
    perf = read("overall_performance")
    fields = "arm Zero_avg Zero_pass Mixed_avg All-correct_avg Numina_avg Omni_avg Omni_pass High_avg P_avg P_pass"
    heads = "模型 Z均 Z过 M均 H均 N均 O均 O过 OH均 P均 P过"
    t["performance"] = table(perf, fields, heads, 3)
    change = read("performance_change")
    for base in ["Initial", "R1"]:
        t[base] = table(
            change[change.baseline.eq(base) & change.arm.ne(base)], fields, heads, 3
        )
    pairs = read("paired_comparisons").query("sample=='max_pair'")
    rows = []
    for x, y in PAIRS:
        f = pairs[(pairs.arm == x) & (pairs.baseline == y)].iloc[:10]
        assert len(f) == 10
        rows.append(
            "#### "
            + x
            + " − "
            + y
            + "\n\n"
            + table(
                f,
                "domain metric n arm_pct baseline_pct pp lo hi",
                f"队列 指标 配对题 {x}% {y}% 差pp 下限 上限",
                3,
            )
        )
    t["pairs"] = "\n\n".join(rows)
    s = read("consolidation")
    t["D"] = table(
        s,
        "domain metric n baseline_pct arm_pct pp lo hi",
        "队列 指标 n C2% D2% 差pp 下限 上限",
        3,
    )
    t["interaction"] = table(
        read("stratum_contrasts").query("metric not in ['mixed','nonconstant']"),
        "metric P_delta_pp R_delta_pp difference_pp lo_pp hi_pp",
        "指标 P差 R差 交互差 下限 上限",
        3,
    )
    t["mixed"] = table(
        read("mixed_followup").query("group=='Primary' & selection in ['own','both']"),
        "selection arm n zero one two_three four_seven eight avg",
        "入组 臂 n 0 1 2–3 4–7 8 Avg@8%",
    )
    g = read("guidance_credit_analysis")
    t["guidance"] = table(
        g[g.section == "distribution"],
        "item n mean sd p10 p50 p90 p95 p99",
        "量 n 均值 标准差 P10 P50 P90 P95 P99",
        4,
    )
    t["category"] = table(
        g[g.section == "category"],
        "item n pool_share high high_share high_rate",
        "表面类别 token数 基数% 高权数 高权中占比% 类内高权率%",
    )
    t["acq"] = table(
        read("acquisition_retention").query(
            "sample=='common' & arm not in ['Initial','R1']"
        ),
        "domain arm n avg pass ge2 ge4 joint correct solved new_vs_Initial new_vs_R1 new_vs_both",
        "队列 臂 n 均值% 覆盖% ≥2% ≥4% 双中% 正确次 成功题 新于I 新于R1 双零新解",
        3,
    )
    t["overlap"] = table(
        read("overlap"),
        "baseline n both base_only E2_only neither",
        "对照 配对题 共同成功 仅对照 仅E2 均未成功",
    )
    h = read("transition_analysis")
    r = h[h.domain != "Zero"]
    t["ret"] = table(
        r,
        "domain arm R1_avg avg delta_pp R1_success keep_pct R1_perfect perfect_keep_pct R1_repeat repeat",
        "组 臂 R1均值% R2均值% 差pp R1成功 仍成功% R1全对 仍全对% R1双中% R2双中%",
    )
    t["forget"] = table(
        r,
        "domain arm lost gained net_loss lost_cap_parsed lost_cap_unparsed lost_stop_parsed lost_stop_unparsed net_parsed net_unparsed",
        "组 臂 正→错 错→正 净损 截解 截未 停解 停未 可解净损 未解净损",
    )
    t["length"] = table(
        r,
        "domain arm R1_length length lost_before_tokens lost_after_tokens R1_cap cap R1_parse parse repeat_lost",
        "组 臂 R1长 R2长 失分前长 失分后长 R1截% R2截% R1解析% R2解析% 丢重复",
    )
    t["transition"] = table(
        h[h.domain != "High"],
        "domain arm R1_zero zero_success zero_one zero_repeat R1_success stronger regressed R1_perfect lost_perfect",
        "组 臂 R1零 零→成功 零→1 零→≥2 R1成功 变稳 归零 R1全对 失全对",
    )
    e = read("eaft_weight_analysis")
    t["strength"] = table(
        e[e.section == "intensity"],
        "item n tokens token_mean question_mean ce weighted ratio active_ratio",
        "组段 题数 token数 token均权 题均权 CE 加权CE 两均值比 活跃归一比",
        4,
    )
    t["weights"] = table(
        e[e.section == "question"],
        "item mean p10 p25 p50 p75 p90 p95 p99",
        "量 均值 P10 P25 P50 P75 P90 P95 P99",
        4,
    )
    t["grad"] = table(
        e[e.section == "grad"],
        "item n mean p50 p95 maximum clipped pct",
        "组 批数 均值 中位 P95 最大 裁剪批 裁剪率%",
        3,
    )
    t["split"] = table(
        split_p(),
        "group n a_correct e_correct a_solved e_solved",
        "P组 题数 A2正确次 E2正确次 A2成功题 E2成功题",
    )
    sub = read("subgroup_analysis")
    for label in ["quartile", "quartile_P", "relation"]:
        f = sub[sub.group == label].copy()
        f.loc[f.n8 == 0, ["A_only", "E_only"]] = np.nan
        t[label] = table(
            f,
            "label n n8 weight length ce weighted_ce A2 E2 C2 A_minus_E lo hi A_only E_only",
            "分组 n K8题 均权 示范长 CE 加权CE A2% E2% C2% A−E 下限 上限 仅A 仅E",
            3,
        )
    t["features"] = table(
        sub[sub.group.isin(["quartile", "relation", "success"])],
        "label features nll entropy early_entropy",
        "分组 匹配题 NLL 轨迹熵 前段熵",
        3,
    )
    t["relation_pre"] = table(
        read("relation_interaction").query("arm=='E2'"),
        "metric relation n x_pct y_pct pp lo hi",
        "指标 组 n E2% A2% 差pp 下限 上限",
        3,
    )
    source = Path(__file__).parent
    text = (source / "report_template.md").read_text()
    for key, v in t.items():
        assert "{{" + key + "}}" in text, key
        text = text.replace("{{" + key + "}}", v)
    assert "{{" not in text
    (OUT / "PHASE6AB_JOINT_ANALYSIS_REPORT.md").write_text(text)
    (OUT / "EXECUTIVE_SUMMARY.md").write_text((source / "summary.md").read_text())


def verify():
    fork = load(E / "formal/E/fork.json")
    orig = load(D / "formal/D/fork.json")
    assert (
        fork["sha"]
        == orig["sha"]
        == load(E / "protocol.json")["parent"]
        == load(D / "protocol.json")["checkpoint_sha"]
    )
    assert (
        load(E / "completion.json")["identity"]["commit"]
        == "f5c7dbc5ed5ba9a304d5d867fa5bdbd501995a21"
    )
    assert load(D / "completion.json")["engineering_pass"] is False
    assert (
        load(E / "training.json")["passed"]
        and load(D / "tests/training.json")["passed"]
    )
    assert len(read("overall_performance")) == 7
    f = read("transition_analysis")
    assert (f.lost == f.filter(regex="^lost_(cap|stop)").sum(axis=1)).all()
    assert (f.net_loss == f.net_parsed + f.net_unparsed).all()
    assert (f.zero_success == f.zero_one + f.zero_repeat).all()
    assert np.allclose(f.net_loss, -f.n * f.k * f.delta_pp / 100)
    pairs = read("paired_comparisons")
    assert len(pairs) == 352 and pairs.n.gt(0).all()
    assert np.allclose(pairs.arm_pct - pairs.baseline_pct, pairs.pp, atol=1e-6)
    assert len(read("guidance_responses")) == 261 and len(read("eaft_questions")) == 456
    assert all(
        (OUT / f"figures/Figure_{j:02}.{ext}").stat().st_size > 3000
        for j in range(1, 9)
        for ext in ["pdf", "png"]
    )
    meta = dict(
        parent=fork["sha"],
        D2_training=pd.read_csv(D / "costs.csv").iloc[0].to_dict(),
        E2_training=load(next((E / "logs").glob("cost-formal-*.json"))),
        E2=load(E / "completion.json")["identity"],
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        matplotlib=matplotlib.__version__,
        tokenizers=tokenizers.__version__,
        bootstrap=10000,
        seed=42,
    )
    (OUT / "analysis_receipt.json").write_text(
        json.dumps(meta, indent=2, default=str).replace("NaN", "null")
    )


if __name__ == "__main__":
    verify()
    render()
