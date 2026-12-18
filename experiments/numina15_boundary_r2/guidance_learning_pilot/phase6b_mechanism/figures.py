"""Figures from summary CSVs. No model or training imports."""

import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.ticker import PercentFormatter

root = Path(sys.argv[1])
dest = root / "figures"
dest.mkdir(exist_ok=True)


def read(name):
    return pd.read_csv(root / (name + ".csv"))


ink = "#163149"
muted = "#496279"
gold = "#BA5318"
teal = "#007B78"
blue = "#225991"
gray = "#7B8FA3"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#C6D4DB",
        "text.color": ink,
        "axes.labelcolor": muted,
        "xtick.color": muted,
        "ytick.color": muted,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 10.5,
        "axes.titlepad": 12,
        "axes.axisbelow": True,
        "grid.color": "#E1E8ED",
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "axes.facecolor": "white",
    }
)


def frame(n, title, cols, widths, h=3.95):
    fig, ax = plt.subplots(
        1, cols, figsize=(11.6, h), gridspec_kw={"width_ratios": widths}
    )
    fig.subplots_adjust(left=0.074, right=0.977, top=0.74, bottom=0.23, wspace=0.34)
    fig.text(
        0.027, 0.92, f"{n:02}    |    " + title, fontsize=15, weight="bold", va="center"
    )
    return fig, ax


def save(f, num, caption):
    f.text(0.027, 0.045, caption, fontsize=8.3, color=muted)
    for ext in ["pdf", "png"]:
        f.savefig(dest / f"Figure_{num:02}.{ext}", dpi=290, facecolor="white")
    plt.close(f)


fig, (a, b, c) = frame(
    1, "EAFT changes both the weight mass and its allocation", 3, [1, 1, 0.99]
)
h = read("weight_histogram").query("split=='all'")
a.bar(h.lower + 0.05, h.pct, width=0.091, color=[gold] + [teal] * 9)
a.set(
    xlim=(0, 1),
    ylim=(0, 73),
    xlabel="Entropy weight",
    ylabel="Share of supervised tokens",
)
a.yaxis.set_major_formatter(PercentFormatter(100))
a.grid(axis="y")
a.text(0.05, 66, "63.75%", color=gold, weight="bold")
a.set_title("A    Recorded token histogram")
s = read("eaft_weights")
u = s.iloc[0]
keys = ["ce", "uniform_ce", "weighted_ce"]
color = [blue, gray, teal]
for j, key in enumerate(keys):
    v = u["question_" + key]
    b.bar(j, v, color=color[j], width=0.63)
    b.text(j, v + 0.024, f"{v:.3f}", ha="center", color=color[j], weight="bold")
b.set(
    ylim=(0, 0.87),
    xticks=[0, 1, 2],
    xticklabels=["Plain", "Uniform", "EAFT"],
    ylabel="Mean loss per question (nats)",
)
b.grid(axis="y")
b.set_title("B    Same student logits")
t = s[s.split == "batch_group"]
for key, label, cl in zip(keys, ["Plain", "Uniform", "EAFT"], color):
    c.plot(
        range(1, 6), t["question_" + key], marker="o", ms=4, color=cl, lw=2, label=label
    )
c.set(xlabel="R2 block (50 batches each)", xticks=range(1, 6), ylim=(0, 1.19))
c.grid(axis="y")
c.legend(loc="upper right", fontsize=8)
c.set_title("C    Loss by training block")
save(
    fig,
    1,
    "Exploratory   /   456 questions, 248,558 tokens. Uniform uses each demonstration’s own mean weight. All loss values use the same E2 forward pass.",
)

fig, axs = frame(
    2,
    "Independent successes on the frozen persistent-failure cohort",
    3,
    [1, 1, 1],
    h=4.6,
)
data = read("acquisition_transitions").query("sample=='pair'")
levels = ["0", "1", "2-3", "4-7", "8"]
cmap = LinearSegmentedColormap.from_list(
    "bluegray", ["#F4F7F9", "#A0DCD0", "#248887", "#143A5A"]
)
norm = PowerNorm(0.30, 0, 365)
for i, ((x, y), f) in enumerate(data.groupby(["first", "second"], sort=False)):
    ax = axs[i]
    v = f[levels].values
    ax.imshow(v, cmap=cmap, norm=norm)
    ax.set(
        xticks=range(5),
        xticklabels=levels,
        yticks=range(5),
        yticklabels=levels,
        ylabel=x + " correct / 8",
        xlabel=y + " correct / 8",
    )
    ax.set_title(f"{'ABC'[i]}    {x} × {y}    ·    n = {f.n.iloc[0]}")
    ax.set_xticks(np.arange(0.5, 4.5), minor=True)
    ax.set_yticks(np.arange(0.5, 4.5), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    for (r, j), z in np.ndenumerate(v):
        ax.text(
            j,
            r,
            str(z),
            ha="center",
            va="center",
            color="white" if z > 40 else ink if z else "#90A5AE",
            fontsize=10,
            weight="bold" if z else "normal",
        )
    ax.spines.bottom.set_visible(False)
fig.subplots_adjust(top=0.76, bottom=0.19, wspace=0.24, left=0.056, right=0.99)
save(
    fig,
    2,
    "Exploratory   /   Cell values are paired question counts. Darker shading indicates larger counts on a shared power scale. Each contrast uses its maximal complete set.",
)

fig, (a, b) = frame(
    3, "Where E2 regains and loses correct answers relative to A2", 2, [1.05, 1], h=4.2
)
fig.subplots_adjust(left=0.115, right=0.97, wspace=0.29, bottom=0.23)
f = read("forgetting").query("start=='A2' and end=='E2'").reset_index(drop=True)
r = read("retention_intervals").query("start=='A2' and end=='E2'")
y = np.arange(4)
labels = ["All-correct", "Mixed", "Omni Val.", "Omni High"]
for direction, sgn in [("gain", 1), ("lost", -1)]:
    offset = np.zeros(4)
    for key, cl, desc in [
        ("wrong", teal, "Parsed error"),
        ("unparsed", gold, "Unparseable"),
    ]:
        v = sgn * 100 * f[direction + "_" + key] / (f.n * f.k)
        a.barh(
            y, v, left=offset, height=0.49, color=cl, label=desc if sgn == 1 else None
        )
        offset += v
    for j, v in enumerate(offset):
        a.text(
            v + sgn * 0.5,
            j,
            f"{abs(v):.1f}",
            va="center",
            ha="left" if sgn > 0 else "right",
            fontsize=8,
        )
a.set(
    yticks=y,
    yticklabels=labels,
    xlim=(-20, 24),
    xlabel="Lost  ←   % of paired responses   →  Regained",
)
a.set_title("A    Gross transitions by error type")

a.axvline(0, color=ink, lw=0.9)
for key, cl, off in [
    ("net_wrong", teal, -0.18),
    ("net_unparsed", gold, 0),
    ("correct", ink, 0.18),
]:
    v = r[r.metric == key]
    assert list(v.domain) == list(f.domain)
    b.hlines(y + off, v.lo, v.hi, color=cl, lw=1.5)
    b.scatter(
        v.estimate,
        y + off,
        c=cl,
        marker="D" if key == "correct" else "o",
        s=25,
        zorder=3,
    )
b.axvline(0, color=muted, lw=0.9, ls="--")
b.set(yticks=y, yticklabels=labels, xlabel="E2 − A2 (percentage points)")
b.set_title("B    Net contributions and total change")
for ax in [a, b]:
    ax.set_ylim(3.5, -0.5)
    ax.grid(axis="x")
save(
    fig,
    3,
    "Exploratory   /   Teal = parsed error. Orange = unparseable. Diamonds = total. Bars in B show paired 95% intervals. Omni High is a subset of Validation.",
)
