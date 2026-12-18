"""G2-only independent jobs. Historical controls are read-only."""

# ruff: noqa: E402, I001
import collections
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import os
from pathlib import Path
import sys

import numpy as np

import g2  # noqa: F401
from common_e2 import a, digest, dump, identity, load, local_modules, output
from evaluation_e2 import records, ev, cache as old_cache

CONTROLS = ("C2", "A2", "E2", "R1")
E2 = Path(os.environ["KBAT_RUNS"]) / "e2-eaft-r2-20261217/outputs"
REL = a.ARCHIVE / "expanded_characterization/recoverability_groups.csv"
P_METRICS = ("avg", "pass", "repeat", "joint")
METRICS = {
    "P": P_METRICS,
    "Zero": ("avg", "pass"),
    "Mixed": ("avg",),
    "All-correct": ("avg", "all"),
    "Numina": ("avg",),
    "Omni": ("avg", "pass"),
    "High": ("avg",),
}
GATES = {
    "P.avg": 0.30,
    "P.pass": 1.0,
    "All-correct.avg": -1.0,
    "Mixed.avg": -1.0,
    "Omni.avg": -1.0,
}
VALIDATION = ev.roster


def cache(tag, d, path):
    if tag == "E2":
        return E2 / "evaluation/E2" / d / path.name
    return old_cache(tag, d, path)


def prompts():
    # Freeze/infer only need the archived Validation prompts. No golds or other splits.
    result = [
        {k: r[k] for k in ("id", "prompt", "region")}
        for p in sorted((E2 / "evaluation/E2/Omni").glob("*.jsonl"))
        for r in a.read(p)
        if r["sample_index"] == 0
    ]
    assert len(result) == len({r["id"] for r in result}) == 100
    assert sum(r["region"] == "high" for r in result) == 40
    return result


def jobs(out):
    ev.CHECKS = {"G2": ("G", 2)}
    ev.OUT = out
    ev.roster = prompts
    return list(ev.jobs())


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
    if any(
        d == "Omni" and not f.with_suffix(".grades").exists() for _, d, _, f in tasks
    ):
        # The frozen grader resolves only Val source indices. Bind their order to E2.
        validation = VALIDATION()
        assert [
            {k: r[k] for k in ("id", "prompt", "region")} for r in validation
        ] == prompts()
        golds = {r["id"]: r["answer"] for r in validation}
        for _, d, rs, _ in tasks:
            if d == "Omni":
                for row in rs:
                    row["answer"] = golds[row["id"]]
    ev.OUT = a.OUT
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(ev.grade, tasks))
    data = {}
    for _, d, rs, file in tasks:
        for tag in ("G2", *CONTROLS):
            f = file if tag == "G2" else cache(tag, d, file)
            rows = records(tag, d, rs, f)
            grades = a.read(f.with_suffix(".grades"))
            for r, g in zip(rows, grades, strict=True):
                i = r["id"]
                assert (i, r["sample_index"]) == (g["id"], g["sample_index"])
                assert g["reward"] in (None, 0, 1)
                q = data.setdefault(i, dict(domain=d, region=r["region"], arms={}))
                assert q["domain"] == d and (d != "Omni" or q["region"] == r["region"])
                draws = q["arms"].setdefault(tag, [])
                assert len(draws) == g["sample_index"]
                draws.append(
                    dict(
                        score=g["reward"],
                        grade=g["grade"],
                        parseable=g["parseable"],
                        truncated=r["finish_reason"] == "length",
                        tokens=r["output_tokens"],
                    )
                )
    assert len(data) == 2100
    for t in ("G2", *CONTROLS):
        assert sum(len(q["arms"][t]) for q in data.values()) == 10800
    return data


def relation(ids):
    with REL.open() as f:
        raw = list(csv.DictReader(f))
    assert len(raw) == len({r["id"] for r in raw}) == 500
    groups = {
        k: [] for k in ("R0", "R1-7", "R8", "Rmissing", "A", "B1", "B2", "C", "U")
    }
    for v in raw:
        i = v["id"]
        if i not in ids:
            continue
        group = v["subgroup"]
        groups[group].append(i)
        if int(v["R_graded_draws"]) != 8:
            assert group == "U"
            groups["Rmissing"].append(i)
        else:
            n = int(float(v["R_observed_successes"]))
            assert 0 <= n <= 8
            assert group == (
                "A"
                if float(v["c0_correct"]) > 0
                else "C"
                if n == 0
                else "B2"
                if n == 8
                else "B1"
            )
            groups["R0" if n == 0 else "R8" if n == 8 else "R1-7"].append(i)
    assert sum(map(len, groups.values())) == 2 * len(ids) == 804
    groups["Rpositive"] = groups["R1-7"] + groups["R8"]
    groups["B1+B2"] = groups["B1"] + groups["B2"]
    return groups


def score(draws, k, metric):
    selected = draws[:k]
    assert len(selected) == k
    bad = {r["grade"] for r in selected if r["score"] is None}
    if metric == "parseable" and any(r[metric] is None for r in selected):
        bad.add("parse_unknown")
    if bad:
        return None, "+".join(sorted(bad))
    if metric in ("parseable", "tokens", "truncated"):
        return sum(r[metric] for r in selected) / k, ""
    s = sum(r["score"] for r in selected)
    return {
        "avg": s / k,
        "pass": float(s > 0),
        "repeat": float(s >= 2),
        "joint": s * (s - 1) / 56,
        "all": float(s == k),
    }[metric], ""


def boot(x, rng):
    return np.concatenate(
        [x[rng.integers(len(x), size=(250, len(x)))].mean(axis=1) for _ in range(40)]
    )


def contrast(data, ids, k, metric, tags):
    values = []
    reasons = collections.Counter()
    for i in ids:
        scores = [score(data[i]["arms"][t], k, metric) for t in tags]
        bad = [
            t + "/" + s[1] for t, s in zip(tags, scores, strict=True) if s[0] is None
        ]
        if bad:
            reasons[";".join(bad)] += 1
        else:
            values.append([s[0] for s in scores])
    row = dict(
        N=len(values), eligible=len(ids), excluded=json.dumps(reasons, sort_keys=True)
    )
    y = np.asarray(values, dtype=float).reshape(-1, len(tags)) * (
        1 if metric == "tokens" else 100
    )
    for j, tag in enumerate(tags):
        row[tag] = float(y[:, j].mean()) if len(y) else None
        if j:
            x = y[:, 0] - y[:, j]
            keys = ["G2-" + tag + s for s in ("", "_lo", "_hi")]
            vals = (
                [
                    float(x.mean()),
                    *np.quantile(
                        boot(x, np.random.default_rng(42)), [0.025, 0.975]
                    ).tolist(),
                ]
                if len(y)
                else [None] * 3
            )
            row.update(zip(keys, vals, strict=True))
    return row, y[:, 0] - y[:, 1]


def analyze(data, pids, groups):
    domains = {d: [i for i, q in data.items() if q["domain"] == d] for d in ev.DOMAINS}
    selected = set(pids)
    domains.update(
        P=[i for i in domains["Zero"] if i in selected],
        Numina=[i for i, q in data.items() if q["domain"] != "Omni"],
        High=[i for i in domains["Omni"] if data[i]["region"] == "high"],
    )
    assert len(domains["High"]) == 40 and set(pids) <= set(domains["Zero"])
    scores = []
    checks = {}
    for d, ids in domains.items():
        k = 8 if d in ("Zero", "P", "High", "Omni") else 4
        for metric in (*METRICS[d], "parseable", "truncated", "tokens"):
            for control in CONTROLS:
                r, _ = contrast(data, ids, k, metric, ["G2", control])
                delta = r["G2-" + control]
                scores.append(
                    dict(
                        domain=d,
                        metric=metric,
                        K=k,
                        unit="tokens" if metric == "tokens" else "pp",
                        control=control,
                        N=r["N"],
                        eligible=r["eligible"],
                        excluded=r["excluded"],
                        G2=r["G2"],
                        baseline=r[control],
                        difference=delta,
                        lo=r["G2-" + control + "_lo"],
                        hi=r["G2-" + control + "_hi"],
                    )
                )
                key = f"{d}.{metric}"
                if key in GATES and control == "C2":
                    checks[key] = (
                        None if delta is None else bool(delta >= GATES[key] - 1e-12)
                    )
    assert checks.keys() == GATES.keys()
    layers = []
    differences = []
    for metric in P_METRICS:
        paired = {}
        for name, ids in groups.items():
            for tags in (
                ["G2", "C2", "A2", "E2"],
                ["G2", "C2"],
                ["G2", "A2"],
                ["G2", "E2"],
            ):
                row, x = contrast(data, ids, 8, metric, tags)
                layers.append(
                    dict(
                        group=name,
                        metric=metric,
                        sample="common" if len(tags) > 2 else tags[1],
                        **row,
                    )
                )
                if tags == ["G2", "C2"]:
                    paired[name] = x
        for one, two in [("R0", "Rpositive"), ("C", "B1+B2")]:
            x, y = paired[one], paired[two]
            row = dict(
                metric=metric,
                first=one,
                second=two,
                n1=len(x),
                n2=len(y),
                delta=None,
                lo=None,
                hi=None,
            )
            if len(x) and len(y):
                rng = np.random.default_rng(42)
                z = boot(x, rng) - boot(y, rng)
                row.update(
                    delta=float(x.mean() - y.mean()),
                    lo=float(np.quantile(z, 0.025)),
                    hi=float(np.quantile(z, 0.975)),
                )
            differences.append(row)
    return scores, layers, differences, checks


def write(out, name, rows):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    a.atomic(out / name, s.getvalue())


def report(out, hours):
    protocol = load(out / "protocol.json")
    data = collect(out)
    dump(out / "questions.json", data)
    scores, layers, diffs, gates = analyze(data, protocol["P"], protocol["relation"])
    write(out, "results.csv", scores)
    write(out, "relation.csv", layers)
    write(out, "delta.csv", diffs)
    verdict = (
        "unknown"
        if None in gates.values()
        else "通过"
        if all(gates.values())
        else "未通过"
    )
    lines = [
        "# G2 独立评估",
        "",
        f"工程筛选{verdict}。计入日志的 GPU 小时 {hours:.2f}。",
        "",
        "逐指标完整配对，按题 bootstrap 10,000 次、seed 42。Numina 为训练题独立评估，Omni 仅 Validation。两项主指标为 P Avg@8 与 All-correct Avg@4。",
        "",
        "|组|指标|对照|配对题|G2 %|对照 %|差 pp|95% CI|",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in scores:
        if r["metric"] in METRICS[r["domain"]]:
            lines.append(
                "|{domain}|{metric}|{control}|{N}|{G2}|{baseline}|{difference}|[{lo}, {hi}]|".format(
                    **{
                        k: round(v, 4) if isinstance(v, float) else v
                        for k, v in r.items()
                    }
                )
            )
    lines += [
        "",
        str(gates),
        "",
        "工程阈值不检验显著性、等效性或非劣性。跨零区间方向不确定。区间不含重训波动。Relation 的探索性组间差见 delta.csv，先在每组内按题配对，再独立重采样两组。组间差无法识别单题因果效应。",
    ]
    a.atomic(out / "REPORT.md", "\n".join(lines) + "\n")
    dump(
        out / "completion.json",
        dict(
            identity=identity(),
            gpu_hours=hours,
            responses=10800,
            gates=gates,
            sha256={
                p: digest(out / p)
                for p in (
                    "training.json",
                    "smoke.json",
                    "questions.json",
                    "results.csv",
                    "relation.csv",
                    "delta.csv",
                    "REPORT.md",
                )
            },
        ),
    )


if __name__ == "__main__":
    assert os.environ["G2_SESSION"] == identity()["protocol"] and sys.argv[1] in (
        "numina",
        "omni",
    )
    jobs(output())
    assert (
        local_modules().items() <= load(output() / "protocol.json")["modules"].items()
    )
    ev.infer(sys.argv[1] == "omni")
