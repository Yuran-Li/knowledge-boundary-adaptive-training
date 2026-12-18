"""Use A2 independent jobs unchanged. Only E2 gets new generations."""

import collections
import csv
import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from common_e2 import a, digest, dump, identity, load, local_modules, output
import evaluation5 as ev

CONTROLS = ("A2", "R1", "C2", "B2")
METRICS = {
    "保留": ("All-correct", "avg"),
    "平均获取": ("P", "avg"),
    "覆盖": ("P", "pass"),
    "至少两次": ("P", "repeat"),
    "两次联合": ("P", "joint"),
    "Zero均值": ("Zero", "avg"),
    "Zero覆盖": ("Zero", "pass"),
    "Mixed均值": ("Mixed", "avg"),
    "泛化": ("Omni", "avg"),
}


def jobs(out):
    ev.CHECKS = {"E2": ("E", 2)}
    ev.OUT = out
    return list(ev.jobs())


def cache(control, domain, path):
    root = a.C_INPUTS if control == "C2" else a.R1_INPUTS
    return root / "evaluation" / control / domain / path.name


def records(name, d, rs, f):
    rows = a.read(f)
    expected = [
        (r["id"], j, s, r["prompt"], name, d)
        for r in rs
        for j, s in enumerate(ev.seeds(d))
    ]
    assert [
        (
            r["id"],
            r["sample_index"],
            r["seed"],
            r["prompt"],
            r["checkpoint"],
            r["domain"],
        )
        for r in rows
    ] == expected
    assert all(
        r["finish_reason"] in ("length", "stop")
        and 0 < len(r["token_ids"]) == r["output_tokens"] <= 4096
        for r in rows
    )
    return rows


def remaining(out, omni):
    left = 0
    for name, d, rs, f in jobs(out):
        if (d == "Omni") != omni:
            continue
        if f.exists():
            records(name, d, rs, f)
            if not f.with_suffix(".timing").exists():
                # A2 raw output is atomic. Never regenerate it after a timing-only interruption.
                dump(
                    f.with_suffix(".timing"),
                    dict(
                        recovered=True,
                        seconds=None,
                        responses=len(rs) * len(ev.seeds(d)),
                    ),
                )
        else:
            assert (
                not f.with_suffix(".timing").exists()
                and not f.with_suffix(".grades").exists()
            )
            left += 1
    return left


def collect(out):
    tasks = jobs(out)
    ev.OUT = a.OUT  # grade_numina5.py lives in the frozen A2 code directory
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(ev.grade, tasks))
    counts = collections.Counter()
    data = {}
    for _, d, rs, file in tasks:
        for tag in ("E2", *CONTROLS):
            f = file if tag == "E2" else cache(tag, d, file)
            rows = records(tag, d, rs, f)
            grades = a.read(f.with_suffix(".grades"))
            for r, g in zip(rows, grades, strict=True):
                i = r["id"]
                assert (i, r["sample_index"]) == (g["id"], g["sample_index"])
                assert g["reward"] in (None, 0, 1)
                row = data.setdefault((d, i), {}).setdefault(tag, dict(s=0, unknown=[]))
                if g["reward"] is None:
                    row["unknown"].append([r["sample_index"], g["grade"]])
                else:
                    row["s"] += int(g["reward"])
                counts[tag] += 1
    assert len(data) == 2100 and all(counts[t] == 10800 for t in ("E2", *CONTROLS))
    return data


def score(s, k, metric):
    return {
        "avg": s / k,
        "pass": int(s > 0),
        "repeat": int(s >= 2),
        "joint": s * (s - 1) / 56,
    }[metric]


def paired(data, pids, domain, metric, control):
    pairs = []
    reasons = collections.Counter()
    for (d, i), rows in data.items():
        if not (d == domain or (domain == "P" and d == "Zero" and i in pids)):
            continue
        bad = sorted(
            {
                tag + "/" + why
                for tag in ("E2", control)
                for _, why in rows[tag]["unknown"]
            }
        )
        if bad:
            reasons[" + ".join(bad)] += 1
            continue
        pairs.append(
            [score(rows[tag]["s"], len(ev.seeds(d)), metric) for tag in ("E2", control)]
        )
    result = dict(
        domain=domain,
        metric=metric,
        control=control,
        n=len(pairs),
        excluded=dict(reasons),
    )
    if not pairs:
        return dict(
            **result,
            E2=None,
            baseline=None,
            pp=None,
            lo=None,
            hi=None,
            direction="unknown",
        )
    x, y = np.asarray(pairs, dtype=float).T
    delta = (x - y) * 100
    rng = np.random.default_rng(42)
    # Resample whole matched questions, never individual completions.
    draws = np.concatenate(
        [delta[rng.integers(len(x), size=(250, len(x)))].mean(1) for _ in range(40)]
    )
    lo, hi = np.quantile(draws, [0.025, 0.975]).tolist()
    return dict(
        **result,
        E2=float(x.mean() * 100),
        baseline=float(y.mean() * 100),
        pp=float(delta.mean()),
        lo=lo,
        hi=hi,
        direction="方向不确定" if lo <= 0 <= hi else "正" if lo > 0 else "负",
    )


def verdict(ret, acq):
    if ret is None or acq is None:
        return "unknown"
    if min(ret, acq) >= 0 and max(ret, acq) > 0:
        return "值得进一步验证"
    if max(ret, acq) <= 0:
        return "未见共同改善"
    return "获取与保留存在取舍"


def report(out, hours):
    data = collect(out)
    pids = set(load(out / "protocol.json")["P"])
    assert len(pids) == 402
    dump(
        out / "questions.json",
        [
            dict(domain=d, id=i, k=len(ev.seeds(d)), P=i in pids, arms=v)
            for (d, i), v in data.items()
        ],
    )
    rows = [
        dict(label=label, **paired(data, pids, d, m, c))
        for c in CONTROLS
        for label, (d, m) in METRICS.items()
    ]
    dump(out / "paired.json", rows)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    a.atomic(out / "results.csv", stream.getvalue())

    def fmt(v):
        return "unknown" if v is None else f"{v:.3f}"

    def delta(label, c):
        return next(r["pp"] for r in rows if r["label"] == label and r["control"] == c)

    audit = load(out / "training.json")
    lines = [
        "# E2 独立评估",
        f"两主指标点估计判读为{verdict(rows[0]['pp'], rows[1]['pp'])}。逐项不确定性见表。",
        f"保留相对 C2 为 {fmt(delta('保留', 'C2'))} pp，P 覆盖相对 A2 为 {fmt(delta('覆盖', 'A2'))} pp。",
        "Numina 为训练题独立评估，泛化仅指 Omni Validation。P 固定为分叉前 402 题。两次联合为 s(s−1)/56。",
        "均值以百分数表示，差值为 E2 减对照的百分点。逐项仅纳入双方完整评分题，排除原因与题数见末列。",
        "",
        "|指标|组|对照|配对题数|E2|对照均值|差|95% 区间|方向|排除|",
        "|---|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"|{r['label']}|{r['domain']}|{r['control']}|{r['n']}|{fmt(r['E2'])}|{fmt(r['baseline'])}|{fmt(r['pp'])}|[{fmt(r['lo'])}, {fmt(r['hi'])}]|{r['direction']}|{r['excluded']}|"
        )
    lines.extend(
        [
            "",
            f"GPU 小时 {hours:.3f}，训练路由 {audit['routes']}。按题统计见 questions.json，权重摘要见 training.json。",
            "按题配对 bootstrap 10,000 次，seed 42。区间不含重训不确定性，不据此断言等效、非劣或必然遗忘。",
            "EAFT 同时改变监督分布与总强度，触发和权重仅作描述，不能确认错误知识。未观察 R3 转入 RLVR。",
        ]
    )
    a.atomic(out / "REPORT.md", "\n".join(lines) + "\n")
    dump(
        out / "completion.json",
        dict(
            identity=identity(),
            gpu_hours=hours,
            responses=10800,
            sha256={
                p: digest(out / p)
                for p in (
                    "training.json",
                    "questions.json",
                    "paired.json",
                    "results.csv",
                    "REPORT.md",
                    "smoke.json",
                )
            },
        ),
    )


if __name__ == "__main__":
    assert os.environ["E2_SESSION"] == identity()["protocol"] and sys.argv[1] in (
        "numina",
        "omni",
    )
    jobs(output())
    assert (
        local_modules().items() <= load(output() / "protocol.json")["modules"].items()
    )
    ev.infer(sys.argv[1] == "omni")
