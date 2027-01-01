"""Reconstruct coefficients and freeze historical batches before accessing gradients."""

import collections
import csv
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.kbat.common import digest, read, sha, write
from src.kbat.online_f2.interaction import coefficients
from src.kbat.router_b import decide


def table(f, rows):
    with f.open("w") as out:
        w = csv.DictWriter(out, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def records(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def inspect(grade, auto, step):
    a = grade["rewards"]
    r = [decide(a[i : i + 8], "M1-F") for i in range(0, 128, 8)]
    assert (
        len(a) == len(auto["slots"]) == 128
        and [x["reward"] for x in auto["slots"]] == a
    )
    assert [list(p.advantage) for p in r] == grade["advantage"]
    c = collections.Counter(x.action for x in r)
    m, z = c["GRPO"], c["OPSD"]
    row = dict(
        step=step,
        epoch=1 + (step - 1) // 64,
        M=m,
        Z=z,
        All=c["SKIP_ALL_CORRECT"],
        U=c["SKIP_UNRESOLVED"],
        fault=c["SKIP_SCORER_ERROR"],
        active=m + z,
    )
    row.update(
        invalid=row["U"] + row["fault"], invalid_slots=sum(t in ("F", "U") for t in a)
    )
    for mode, name in [("GRPO", "G"), ("OPSD", "D")]:
        sizes = [
            x["tokens"]
            for j, x in enumerate(auto["slots"])
            if r[j // 8].action == mode and r[j // 8].mask[j % 8]
        ]
        row[name + "_slots"] = len(sizes)
        row[name + "_tokens"] = sum(sizes)
    for name, (g, d) in coefficients(m, z, 1).items():
        row.update(
            {name + "_G": g, name + "_D": d, name + "_ratio": d / g if g else None}
        )
    return row


def summarize(rows):
    report = []
    for scope in ("all", "both"):
        for epoch in (0, 1, 2):
            r = [
                v
                for v in rows
                if (not epoch or v["epoch"] == epoch)
                and (scope == "all" or v["Z"] * v["M"])
            ]
            for weight in ("equal", "active", "M"):
                w = np.array([v.get(weight, 1) for v in r])
                for col in r[0]:
                    if col in ("step", "epoch"):
                        continue
                    t = np.array([v[col] for v in r], float)
                    order = np.argsort(t)
                    qs = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
                    q = (
                        np.quantile(t, qs)
                        if weight == "equal"
                        else t[order][
                            np.searchsorted(w[order].cumsum(), np.array(qs) * sum(w))
                        ]
                    )
                    report.append(
                        dict(
                            scope=scope,
                            epoch=epoch,
                            weight=weight,
                            batches=len(r),
                            total=int(w.sum()),
                            measure=col,
                            mean=np.average(t, weights=w),
                            **dict(
                                zip(
                                    (
                                        "min",
                                        "p10",
                                        "p25",
                                        "median",
                                        "p75",
                                        "p90",
                                        "max",
                                    ),
                                    q,
                                )
                            ),
                        )
                    )
    return report


def freeze(rows, group, source):
    # Rank tertiles within each phase; span length and information using input-only percentiles.
    result = []
    for phase in (1, 2):
        candidates = [
            r for r in rows if r["Z"] and r["M"] and r["step"] > 1 and group(r) == phase
        ]
        ordered = sorted(candidates, key=lambda r: (r["Z"] / r["active"], r["step"]))
        for name, cell in zip(("low", "mid", "high"), np.array_split(ordered, 3)):
            assert len(cell) >= 2
            fields = ["G_tokens", "D_tokens"] + (
                ["disclosure"] if source == "m1f" else []
            )
            ranks = np.array(
                [
                    [sum(w[k] < r[k] for w in cell) / (len(cell) - 1) for k in fields]
                    for r in cell
                ]
            )
            for target in (0.25, 0.75):
                i = min(
                    (
                        i
                        for i, r in enumerate(cell)
                        if not any(r["step"] == x["step"] for x in result)
                    ),
                    key=lambda i: (((ranks[i] - target) ** 2).sum(), cell[i]["step"]),
                )
                result.append(
                    dict(
                        **cell[i],
                        source=source,
                        phase=phase,
                        stratum=name,
                        target=target,
                    )
                )
    return result


def run(grpo, rq2, prior, out):
    v = grpo / "g0/vault" / grpo.name / "vast68774842/g0"
    point = read(v / "VERIFIED")["point"]
    idx = read(v / "indexes" / point)
    files = idx["files"]
    assert (
        point == read(prior / "replay.json")["online"]["point"]
        and digest([idx["manifest"], files]) == idx["seal"]
    )

    def obj(k):
        f = v / "objects" / files[k]
        assert sha(f) == files[k]
        return read(f)

    rows = []
    old = records(prior / "batches.csv")
    for n in range(1, 129):
        a, b = [obj(f"{name}-{n:03}.json") for name in ("graded", "auto")]
        row = inspect(a, b, n)
        rows.append(row)
        assert (
            int(old[n - 1]["mixed"]) == row["M"]
            and int(old[n - 1]["zero"]) == row["Z"]
            and int(old[n - 1]["old_jobs"]) == row["G_slots"]
        )
        assert (
            sum(x["length"] for x in obj(f"diagnostics-{n:03}.json")["rows"])
            == row["G_tokens"]
        )
    assert (
        sum(r["G_tokens"] for r in rows) == 36780976
        and sum(r["D_tokens"] for r in rows) == 16364749
    )
    table(out / "coefficients.csv", rows)
    table(out / "summary.csv", summarize(rows))
    p = Path(read(rq2 / "source_manifest.json")["train"])
    source = []
    exposure = {
        r["qid"]: float(r["nodes"])
        for r in records(prior / "per_question.csv")
        if r["method"] == "adaptive_f2"
    }
    for n in range(1, 65):
        c, g, a, s = [
            p / f"{k}-{n:03}.json" for k in ("commit", "graded", "auto", "score")
        ]
        assert (
            read(c)["scoring"] == sha(g)
            and read(g)["auto"] == sha(a)
            and read(g)["request"] == digest(read(s))
        )
        b = inspect(read(g), read(a), n)
        q = [
            q
            for q, act in zip(read(s)["batch"]["ids"], read(g)["actions"])
            if act == "OPSD"
        ]
        b.update(
            disclosure=float(np.mean([exposure[i] for i in q])) if q else 0,
            score=sha(s),
            prev=read(p / f"commit-{n - 1:03}.json")["sha"] if n > 1 else None,
        )
        source.append(b)
    table(out / "m1f_batches.csv", source)
    proposal = dict(
        protocol="rank thirds within phase; nearest input ranks to .25/.75; no gradients, post-update scores or model selection",
        primary=freeze(source, lambda r: 1 + int(r["step"] > 32), "m1f"),
        secondary=freeze(rows, lambda r: r["epoch"], "grpo"),
        direct_primary_indices=[0, 5],
        lambda_grid=[0, 0.1, 0.25, 0.5, 1],
        point=point,
        bank=sha(prior / "bank.json"),
    )
    f = out / "selection.json"
    if not f.exists():
        write(f, proposal, exclusive=True)
    assert read(f) == proposal
    print(
        "frozen",
        sha(f),
        [(k, [r["step"] for r in proposal[k]]) for k in ("primary", "secondary")],
    )
    print(
        "positions",
        [
            (
                k,
                sum(
                    r["G_tokens"] + r["D_tokens"] * (5 if k == "primary" else 1)
                    for r in proposal[k]
                ),
            )
            for k in ("primary", "secondary")
        ],
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, hist) = plt.subplots(
        1, 2, figsize=(11, 3.6), width_ratios=[2, 1], layout="constrained"
    )
    for i, color in enumerate(["#00756f", "#b25522"]):
        part = rows[64 * i : 64 * (i + 1)]
        g = [x["native_joint_G"] for x in part]
        ax.plot(
            [x["step"] for x in part],
            g,
            color=color,
            lw=1.15,
            marker=".",
            label=f"Epoch {i + 1} · mean {np.mean(g):.3f}",
        )
        hist.hist(
            g,
            bins=np.linspace(0.35, 1, 14),
            color=color,
            alpha=0.55,
            label=f"Epoch {i + 1}",
        )
    ax.axhline(1, ls="--", lw=1, c="0.35", label="Separate / preserve GRPO")
    ax.set(xlabel="Historical batch", ylabel="GRPO coefficient", ylim=(0.32, 1.06))
    hist.set(xlabel="Native GRPO coefficient", ylabel="Batches")
    for a in (ax, hist):
        a.grid(axis="y", alpha=0.17)
        a.spines[["right", "top"]].set_visible(False)
        a.legend(frameon=False, fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(out / ("normalization." + suffix), dpi=180)


if __name__ == "__main__":
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    run(*map(Path, sys.argv[1:]))
