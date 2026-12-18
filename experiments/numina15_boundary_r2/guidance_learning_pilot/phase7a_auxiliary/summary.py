"""Offline calibration tables. No evaluation scores, optimizer trials or generation."""

import csv
from collections import Counter
import json
from pathlib import Path
import os
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text())


def save(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stats(values):
    x = np.asarray(values, dtype=float)
    assert np.isfinite(x).all()
    return dict(
        mean=float(x.mean()),
        **dict(
            zip(
                ("min", "p10", "median", "p90", "max"),
                np.quantile(x, [0, 0.1, 0.5, 0.9, 1]).tolist(),
                strict=True,
            )
        ),
    )


def history():
    root = (
        Path(os.environ["KBAT_HISTORY"])
        / "experiments/numina15_boundary_r2/guidance_learning_pilot"
    )
    data = {}
    for arm, folder, target in [
        ("A", "phase5a_kbat", "SFT"),
        ("C", "phase5b_no_sft", "OPSD"),
    ]:
        rows = [
            read(root / folder / f"formal/{arm}/batches/{n:04d}/metrics.json")
            for n in range(251, 501)
        ]
        parts = [v["components"][target] for v in rows if v["components"][target][5]]
        count = sum(x[5] for x in parts)
        data[target] = dict(
            batches=len(parts),
            questions=int(count / (8 if arm == "C" else 1)),
            pooled=sum(x[0] for x in parts) / count,
            both_norms=sum(
                {"SFT", "OPSD"} <= set(v["grad_by_objective"] or {}) for v in rows
            ),
            hours=sum(v["seconds"] for v in rows) / 3600,
            peak_gib=max(v["peak_trainer_bytes"] for v in rows) / 2**30,
            **stats([x[0] / x[5] for x in parts]),
        )
    return data


def grid(rows, coefficients):
    r = np.array([v["ratio"] for v in rows])
    c = np.clip([v["cosine"] for v in rows], -1, 1)
    result = []
    for k in coefficients:
        x = k * r
        along = 1 + x * c
        transverse = x * np.sqrt(1 - c * c)
        row = {
            "lambda_aux": k,
            "above_1": int((x > 1).sum()),
            "above_0_2": int((x > 0.2).sum()),
        }
        for tag, y in [
            ("relative", x),
            ("combined", np.hypot(along, transverse)),
            ("degrees", np.degrees(np.arctan2(transverse, along))),
        ]:
            row.update({tag + "_" + name: value for name, value in stats(y).items()})
        result.append(row)
    return result


def estimate(rows, minimum):
    valid = [
        v
        for v in rows
        if v["ratio"] is not None and v["cosine"] is not None and v["ratio"] > 0
    ]
    if len(valid) < max(minimum, 2):
        raise ValueError("insufficient valid batches, do not freeze")
    x = np.array([v["ratio"] for v in valid])
    med = float(np.median(x))
    lo, hi = np.quantile(
        np.median(np.random.default_rng(42).choice(x, (10000, len(x))), axis=1),
        [0.025, 0.975],
    ).tolist()
    leave = [float(np.median(np.delete(x, j))) for j in range(len(x))]
    return valid, dict(
        r=med,
        ci=[lo, hi],
        leave_one_out=[min(leave), max(leave)],
        candidate=0.1 / med,
        candidate_ci=[0.1 / hi, 0.1 / lo],
        excluded=len(rows) - len(valid),
        needs_review=bool(hi > 2 * lo or len(valid) != len(rows)),
    )


def main(out):
    # The review narrative below applies only to this measured run.
    assert read(out.parent / "run.json")["run_id"] == "g2-cal-r1-20261218"
    sel = read(out / "selection.json")
    receipt = read(out / "gradients.json")
    counts = Counter()
    expected = []
    seeds = set()
    for r in sel["plan"]:
        raw = read(out / f"roll-{r['pos']}.json")
        grades = read(out / f"grades-{r['pos']}.json")
        assert all(raw[k] == v for k, v in r.items()) and raw["sha"] == sel["sha"]
        assert len(raw["responses"]) == len(grades) == len(r["seeds"]) == 8
        assert all(v["score"] in (0, 1) for v in grades)
        if sum(v["score"] for v in grades) == 0:
            expected.append(r)
        counts[raw["source"]] += len(grades)
        seeds.update(r["seeds"])
    assert len(seeds) == 512 and counts == {"new": 488, "C2-251": 24}
    assert expected == read(out / "zeros.json") and receipt["updates"] == 0
    rows = [read(p) for p in sorted(out.glob("batch-*.json"))]
    items = [i for v in rows for i in v.pop("items")]
    assert len(items) == receipt["valid"] and len(rows) == receipt["batches"]
    assert [v["id"] for v in items] == [v["id"] for v in read(out / "zeros.json")]
    for b in rows:
        members = [v for v in items if v["batch"] == b["batch"]]
        assert len(members) == b["n"]
        for k in ("OPSD", "SFT"):
            b[k] = float(np.mean([i[k] for i in members]))
        b["tokens"] = sum(v["tokens"] for v in members)
        b["rollout_tokens"] = sum(sum(v["trajectories"]) for v in members)
    save(out / "questions.csv", items)
    save(out / "batches.csv", rows)
    valid, est = estimate(rows, sel["minimum"])
    assert est["candidate"] == 0.014906067461295556 and len(valid) == 24
    table = grid(valid, [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, est["candidate"]])
    save(out / "coefficients.csv", table)
    sensitivity = {}
    for label, subset in [
        ("first", valid[: len(valid) // 2]),
        ("last", valid[len(valid) // 2 :]),
        ("single", [v for v in valid if v["n"] == 1]),
        ("multi", [v for v in valid if v["n"] >= 2]),
    ]:
        if subset:
            sensitivity[label] = dict(
                n=len(subset), median=float(np.median([v["ratio"] for v in subset]))
            )
    h = history()
    save(out / "historical_scales.csv", [dict(objective=k, **v) for k, v in h.items()])
    costs = [read(p) for p in sorted(out.glob("cost-*.json"))]
    summary = dict(
        sensitivity=sensitivity,
        counts=counts,
        history=h,
        estimate=est,
        receipt=receipt,
        stages=costs,
        gpu_hours=sum(v["seconds"] for v in costs) / 3600,
        trajectory=stats([n for i in items for n in i["trajectories"]]),
        reference=stats([v["tokens"] for v in items]),
    )
    for name, data in [("batch", valid), ("question", items)]:
        t = {
            k: stats([v[k] for v in data if v[k] is not None])
            for k in ("OPSD", "SFT", "opsd_norm", "sft_norm", "ratio", "cosine", "dot")
        }
        t["ratio_of_means"] = t["sft_norm"]["mean"] / t["opsd_norm"]["mean"]
        summary[name] = t
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    b = summary["batch"]
    lines = [
        "# G2 冻结 Shared R1 梯度校准",
        "",
        f"校准提交 {read(out.parent / 'run.json')['commit']}，父 SHA-256 {sel['parent']}。从 570 道训练 Zero 且已做 OPSD 的题按冻结 R2 顺序取前 64。首批 3 题复用 C2 同一适配器和种子的 24 条轨迹，其余 61 题单卡合并请求生成 488 条。只用本次仍为 0/8 的 {len(items)} 题，按原批号组成 {len(rows)} 批，其中有效 {len(valid)} 批。未更新参数，未用评估结果。",
        "",
        "## 目标及历史尺度",
        "",
        "phase5b_no_sft 与 phase5a_kbat 的 objectives.py 一致。学生以裸题和自己的前缀为条件，冻结 Initial 关闭适配器，用完整解答及相同前缀。OPSD 逐位置计算未变温的完整词表 KL(学生‖教师)。每条轨迹先按有效 token 平均，再等权平均 8 条。普通 SFT 以裸题和参考前缀预测原解答、EOS 和换行，完整词表 CE，单份无 padding，128 位分块累加除以全长。两项原系数均为 1。正式每个活跃题只计一次，分卡累积后 SUM，统一裁剪至 1，AdamW 单步。校准只平均同批符合条件的题，先加向量再计算范数，不含其他活跃题。",
        "",
    ]
    for k, x in h.items():
        lines.append(
            f"- {k} 历史 R2 有 {x['batches']} 个触发批、{x['questions']} 题。批内均值的均值 {x['mean']:.5f}，P10/中位/P90 为 {x['p10']:.5f}/{x['median']:.5f}/{x['p90']:.5f}，合并题均值 {x['pooled']:.5f}。同批同时记有两种范数 {x['both_norms']} 次。"
        )
    lines += [
        "",
        "历史批次来自 A2 SFT 和 C2 OPSD 的 metrics.json，取 components 的第 1 项除以第 6 项。训练轨迹及题集不同，A2 两项目标也分属不同题，不能直接配对或用于定系数。",
        "",
        "## 同状态配对测量",
        "",
        "|单位|指标|均值|P10|中位|P90|最小|最大|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for unit in ("batch", "question"):
        for k, x in summary[unit].items():
            if isinstance(x, dict):
                lines.append(
                    f"|{unit}|{k}|"
                    + "|".join(
                        f"{x[m]:.6g}"
                        for m in ("mean", "p10", "median", "p90", "min", "max")
                    )
                    + "|"
                )
    lines += [
        "",
        f"每题 8 条轨迹平均长度 {summary['trajectory']['mean']:.1f}，共 {sum(v['rollout_tokens'] for v in rows)} token。示范平均 {summary['reference']['mean']:.1f}，共 {sum(v['tokens'] for v in rows)} token。可训练 LoRA 参数 {receipt['params']:,}，dropout 0，同题恢复相同 RNG。单卡直接累积裁剪前梯度。批范数均值之比 {b['ratio_of_means']:.5f}，题范数均值之比 {summary['question']['ratio_of_means']:.5f}。",
        "",
        "## 固定候选",
        "",
        "|λ|辅助/原梯度中位|合成/原梯度中位|夹角中位 °|",
        "|---:|---:|---:|---:|",
    ]
    for x in table:
        lines.append(
            "|"
            + "|".join(
                f"{x[k]:.7g}"
                for k in (
                    "lambda_aux",
                    "relative_median",
                    "combined_median",
                    "degrees_median",
                )
            )
            + "|"
        )
    lines += [
        "",
        f"以批比值中位数 r={est['r']:.7g} 计算 0.1/r={est['candidate']:.8g}。按批 bootstrap 10,000 次、seed 42，r 的 95% 百分位区间 {est['ci']}，候选区间 {est['candidate_ci']}。逐批留一中位范围 {est['leave_one_out']}。OPSD 范数 ≤1e-8、零 SFT 或无定义角度不参与，排除 {est['excluded']} 批。稳定性警示 {est['needs_review']}。至少 10 批才输出候选。",
        "",
        "表中按批由比值和余弦作向量合成，未为候选训练。10% 仅为同题原始梯度的工程目标。顺序前缀、批大小、不同打包和单卡累积精度限制外推，区间不覆盖训练随机性和状态漂移。不能预测全批梯度、裁剪后 AdamW 位移、能力获取或保留。",
        "",
        f"单卡生成和梯度阶段合计 {summary['gpu_hours']:.4f} GPU 小时，含进程初始化，不含独立 CPU 评分。梯度阶段峰值分配 {receipt['peak'] / 2**30:.2f} GiB。",
    ]
    lines += [
        "",
        "## 批组成敏感性",
        "",
        "按时间前半、后半，以及单题批、多题批分别报告范数比中位数。样本量是有效批数。",
        "",
    ]
    for label, values in sensitivity.items():
        lines.append(f"- {label}，n={values['n']}，r={values['median']:.5f}")
    lines += [
        "",
        "候选按整批中位数确定，不根据子组、损失比或评估结果调参。正式训练将同题 OPSD 和辅助 SFT 一起除以全批活跃题数，两者相对比例保持，但其与其他题梯度的合成方向未知。",
    ]
    extreme = max(valid, key=lambda r: r["ratio"])
    chosen = table[-1]
    lines += [
        "",
        f"最大比值出现在累计批 {extreme['batch']}，含 {extreme['n']} 道校准题，OPSD 范数 {extreme['opsd_norm']:.5f}，SFT 范数 {extreme['sft_norm']:.5f}。{sum(r['cosine'] < 0 for r in valid)}/{len(valid)} 批梯度余弦为负。负余弦本身不能证明长期干扰。",
        "",
        f"候选下相对贡献 P10–P90 为 {chosen['relative_p10']:.2%}–{chosen['relative_p90']:.2%}，最大 {chosen['relative_max']:.2%}。超过 20% 的有 {chosen['above_0_2']} 批，超过 100% 的有 {chosen['above_1']} 批。固定系数没有逐批限幅。",
    ]
    small = min(items, key=lambda v: v["opsd_norm"])
    parent = next(v for v in valid if v["batch"] == small["batch"])
    trimmed = [
        v["ratio"]
        for v in valid
        if v["batch"] not in (small["batch"], extreme["batch"])
    ]
    lines += [
        "",
        "## 逐题极值与人工复核",
        "",
        f"最小逐题 OPSD 范数为 {small['opsd_norm']:.6g}，该题 SFT 范数 {small['sft_norm']:.5f}，比值 {small['ratio']:.1f}，所在批 {small['batch']} 的聚合比值为 {parent['ratio']:.4f}。逐题比值均值受小分母支配，不用于推荐。作为敏感性分析，同时略去该批与最大批比值所在批时，中位数为 {np.median(trimmed):.5f}。主估计保留两批。",
        "",
        "警示条件为区间上界超过下界 2 倍或出现无效批。区间较宽，固定系数只适合作为初始工程对照。复核留一、前后半段和去极值结果后，建议保留按全体有效批计算的候选。没有使用单题比值均值或按评估结果改系数。",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(est)


if __name__ == "__main__":
    if sys.argv[1] == "history":
        print(history())
    else:
        main(Path(sys.argv[1]))
