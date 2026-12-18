"""Paper figures from aggregate tables only."""

import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

out = Path(sys.argv[1])
folder = out / "figures"
folder.mkdir(exist_ok=True)


def csv(name):
    return pd.read_csv(out / (name + ".csv"))


ink = "#163148"
muted = "#536677"
blue = "#2664AB"
teal = "#087F76"
ochre = "#BF531C"
purple = "#814593"
col = dict(
    zip(
        "Initial R1 A2 B2 C2 D2 E2".split(),
        ["#82909B", "#3E485A", ochre, "#BC8619", blue, teal, purple],
    )
)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#C5D0D8",
        "axes.labelcolor": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "text.color": ink,
        "axes.grid": True,
        "grid.color": "#E3EAEE",
        "grid.linewidth": 0.65,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
    }
)


def layout(n, title, nr, nc, h=4, w=10, **kw):
    fig, axs = plt.subplots(nr, nc, figsize=(w, h), squeeze=False, **kw)
    fig.text(
        0.025,
        1 - 0.24 / h,
        f"FIG. {n:02}",
        fontsize=9,
        weight="bold",
        color=teal,
        va="center",
    )
    fig.text(0.105, 1 - 0.24 / h, title, fontsize=14, weight="bold", va="center")
    return fig, axs.ravel()


def finish(fig, n, note, left=0.09, bottom=0.7, top=0.88, gap=0.3, vertical=0.52):
    h = fig.get_figheight()
    fig.subplots_adjust(
        left=left,
        right=0.975,
        bottom=bottom / h,
        top=1 - top / h,
        wspace=gap,
        hspace=vertical,
    )
    fig.text(0.025, 0.16 / h, note, fontsize=8, color=muted)
    for ext in ("png", "pdf"):
        fig.savefig(
            folder / f"Figure_{n:02}.{ext}",
            dpi=220,
            metadata={"CreationDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)


def forest(ax, t, labels, colors, title):
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color="#667884", lw=1, ls="--")
    for j, (_, p) in enumerate(t.iterrows()):
        ax.plot([p.lo, p.hi], [j, j], color=colors[j], lw=2, solid_capstyle="round")
        ax.scatter(p.pp, j, c=colors[j], s=40, zorder=3, edgecolor="white", lw=0.8)
    ax.set_yticks(range(len(t)), labels)
    ax.set_ylim(len(t) - 0.45, -0.55)
    ax.set_title(title)
    ax.set_xlabel("Paired difference (pp)")
    ax.xaxis.set_major_locator(MaxNLocator(5))


def matrix(ax, raw, rel, labels, rows, fmt=".2f"):
    color = LinearSegmentedColormap.from_list(
        "perf", ["#F4F8FA", "#B9E1DF", "#328C91", "#154765"]
    )
    ax.imshow(rel, aspect="auto", vmin=0, vmax=1, cmap=color)
    ax.grid(False)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(rows)), rows, fontweight="bold")
    ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, pad=6)
    for (i, j), val in np.ndenumerate(raw):
        ax.text(
            j,
            i,
            format(val, fmt),
            ha="center",
            va="center",
            fontsize=9,
            color="white" if rel[i, j] > 0.57 else ink,
        )
    ax.set_xticks(np.arange(-0.5, len(labels)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="white", linewidth=2)
    for s in ax.spines.values():
        s.set_visible(False)


perf = csv("overall_performance").set_index("arm")
arms = list(col)[2:]
keys = [
    "Zero_avg",
    "Zero_pass",
    "Mixed_avg",
    "All-correct_avg",
    "Numina_avg",
    "Omni_avg",
    "Omni_pass",
    "High_avg",
]
fig, ax = layout(1, "Independent evaluation across seven checkpoints", 1, 1, h=4.25)
t = perf[keys]
matrix(
    ax[0],
    t.values,
    ((t - t.min()) / (t.max() - t.min())).values,
    [
        "Zero\nAvg@8",
        "Zero\nPass@8",
        "Mixed\nAvg@4",
        "All-correct\nAvg@4",
        "Numina\nAvg@4",
        "Omni\nAvg@8",
        "Omni\nPass@8",
        "Omni High\nAvg@8",
    ],
    list(t.index),
)
finish(
    fig,
    1,
    "Percent. Darker cells indicate higher values within each column. Numina uses training questions. Omni is held out.",
    top=1.06,
    bottom=0.45,
)

fig, axs = layout(2, "Acquisition, retention and generalization", 2, 2, h=6.6)
pareto = []
for j, (a, x, y) in enumerate(
    zip(
        axs,
        ["Zero_avg", "Zero_pass", "Zero_avg", "P_avg"],
        ["Omni_avg"] * 2 + ["All-correct_avg"] * 2,
    )
):
    xx = (
        "P Avg@8"
        if x == "P_avg"
        else "Zero Pass@8"
        if x == "Zero_pass"
        else "Zero Avg@8"
    )
    yy = "Omni Avg@8" if j < 2 else "All-correct Avg@4"
    a.set_title("ABCD"[j] + "   " + xx + " vs " + yy)
    t = perf[[x, y]]
    front = []
    for tag, (vx, vy) in t.iterrows():
        u = t.loc[arms]
        if (
            tag in arms
            and not ((u[x] >= vx) & (u[y] >= vy) & ((u[x] > vx) | (u[y] > vy))).any()
        ):
            front.append(tag)
        a.scatter(
            vx,
            vy,
            c=col[tag],
            s=52,
            edgecolors="white",
            lw=0.9,
            marker="o" if tag in arms else "s",
            zorder=3,
        )
        offset = (5, 5)
        if j == 0 and tag in ["D2", "E2"]:
            offset = (6, -10)
        if j == 1 and tag in ["B2", "E2"]:
            offset = (-17, -10)
        if j == 1 and tag == "D2":
            offset = (-21, 3)
        if j == 2 and tag in ["E2", "B2"]:
            offset = (-18, -11)
        if j in [2, 3] and tag == "D2":
            offset = (6, -9)
        if j == 3 and tag == "B2":
            offset = (-18, -9)
        a.annotate(
            tag,
            (vx, vy),
            xytext=offset,
            textcoords="offset points",
            color=col[tag],
            fontsize=8,
            weight="bold",
        )
    line = t.loc[front].sort_values(x)
    a.plot(line[x], line[y], ls="--", color=muted, lw=0.9, zorder=1)
    pareto.append(dict(panel=j + 1, x=x, y=y, frontier=" ".join(front)))
    a.set(xlabel=xx + " (%)", ylabel=yy + " (%)")
    a.margins(x=0.17, y=0.18)
    a.xaxis.set_major_locator(MaxNLocator(5))
pd.DataFrame(pareto).to_csv(out / "frontiers.csv", index=False)
finish(
    fig,
    2,
    "Squares are pre-fork references. Dashed lines connect non-dominated R2 point estimates only. No statistical dominance is implied.",
    top=0.86,
    gap=0.28,
    vertical=0.54,
)

fig, axs = layout(3, "Consolidation after prior full-solution guidance", 1, 2, h=4.15)
co = csv("consolidation")
forest(
    axs[0],
    co[co.domain == "Primary"],
    ["Avg@8", "Pass@8", "At least 2", "At least 4", "All 8", "Two-hit"],
    [teal] * 6,
    "A   D2 minus C2, frozen cohort (570)",
)
f = csv("mixed_followup").query("selection=='both' & group=='Primary'")
for j, tag in enumerate(["C2", "D2"]):
    y = (
        f[f.arm == tag]
        .iloc[0][["zero", "one", "two_three", "four_seven", "eight"]]
        .to_numpy(float)
    )
    bars = axs[1].bar(
        np.arange(5) + 0.18 * (2 * j - 1), y, 0.34, color=col[tag], label=tag
    )
    axs[1].bar_label(bars, padding=2, fontsize=8)
axs[1].set_xticks(range(5), ["0", "1", "2–3", "4–7", "8"])
axs[1].set(xlabel="Independent successes out of 8", ylabel="Questions", ylim=(0, 32))
axs[1].set_title("B   Mixed in both training arms (70)")
axs[1].legend(ncol=2, loc="upper left")
finish(
    fig,
    3,
    "A: paired 95% bootstrap intervals. Two-hit = s(s−1)/56.   B: post-fork selection, descriptive only.",
    left=0.12,
    gap=0.34,
)

fig, axs = layout(4, "Guidance credit across eligible reasoning tokens", 1, 2, h=3.9)
hist = csv("guidance_histogram")
for j, label in enumerate(["d", "weight"]):
    a = axs[j]
    f = hist[hist["item"] == label]
    a.bar(
        (f.left + f.right) / 2,
        f.pct,
        width=0.94 * (f.right - f.left),
        color=[blue, teal][j],
    )
    a.axvline(j, color=ochre, ls="--", lw=1)
    a.set_yscale("log")
    a.set_ylabel("Tokens per bin (%, log scale)")
    a.set_xlabel(["Guided minus plain log probability (nats)", "Normalized weight"][j])
    a.set_title(
        ["A   Conditional log-probability shift", "B   Within-response weights"][j]
    )
    a.text(
        0.97,
        0.92,
        [
            "31.44% positive\n1.84% at or above 1 nat",
            "Median 0.961\n3.04% at or above 1.5",
        ][j],
        transform=a.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
    )
finish(
    fig,
    4,
    "641,152 eligible tokens in 248 responses. Panel A folds tails into the outer bins. Dashed lines mark zero shift and unit weight.",
    gap=0.25,
)

fig, axs = layout(
    5, "EAFT relative to SFT escalation and strong controls", 1, 3, h=4.2, w=11
)
pairs = csv("paired_comparisons")
for j, tag in enumerate(["A2", "B2", "C2"]):
    f = pairs.query("arm=='E2' & baseline==@tag & sample=='max_pair'").set_index(
        ["domain", "metric"]
    )
    ix = [
        ("P", "avg"),
        ("P", "pass"),
        ("Zero", "avg"),
        ("Zero", "pass"),
        ("Mixed", "avg"),
        ("All-correct", "avg"),
        ("Omni", "avg"),
        ("High", "avg"),
    ]
    forest(
        axs[j],
        f.loc[ix],
        [
            "P avg",
            "P pass",
            "Zero avg",
            "Zero pass",
            "Mixed",
            "All-correct",
            "Omni",
            "Omni High",
        ]
        if j == 0
        else [""] * 8,
        [ochre] * 4 + [teal] * 2 + [blue] * 2,
        "E2 minus " + tag,
    )
    axs[j].set_xlim(-9, 8)
finish(
    fig,
    5,
    "Complete pairs per contrast. Orange: acquisition. Teal: retention. Blue: held-out validation. Intervals are paired 95% bootstrap intervals.",
    left=0.115,
    gap=0.12,
)

fig, axs = layout(6, "EAFT changes both token emphasis and total loss", 1, 2, h=4)
e = csv("eaft_weight_analysis")
b = e[e.section == "token_bins"]
bars = axs[0].bar(range(5), b.pct, color=purple, width=0.73)
axs[0].set_xticks(range(5), ["0–.1", ".1–.3", ".3–.5", ".5–.8", ".8–1"])
axs[0].bar_label(bars, fmt="%.1f%%", padding=3)
axs[0].set(ylim=(0, 73), xlabel="Entropy weight interval", ylabel="Share of tokens (%)")
axs[0].set_title("A   Recorded weight bins")
t = e[e.section == "intensity"].tail(5)
for k, c, label in [
    ("ce", ochre, "Ordinary CE"),
    ("weighted", purple, "EAFT"),
    ("uniform_proxy", muted, "Mean weight × CE"),
]:
    axs[1].plot(range(5), t[k], marker="o", ms=4, color=c, label=label)
axs[1].set_xticks(
    range(5), ["251–300", "301–350", "351–400", "401–450", "451–500"], fontsize=8
)
axs[1].set(
    xlabel="Cumulative training batch", ylabel="Mean loss per question", ylim=(0, 1.13)
)
axs[1].set_title("B   Same E2 logits, different loss summaries")
axs[1].legend(loc="upper right", fontsize=8)
finish(
    fig,
    6,
    "248,558 reference tokens across 456 questions. Grey shows a same-logit calculation. No uniform-weight control was trained.",
    gap=0.3,
)

fig, axs = layout(
    7,
    "Knowledge boundary and subgroup contrasts",
    1,
    3,
    h=4.05,
    w=11,
    gridspec_kw={"width_ratios": [0.91, 1.1, 1.1]},
)
for j, tag in enumerate(["C2", "D2"]):
    f = co[co.metric == "avg"].set_index("domain").loc[["P", "R"]]
    y = f["baseline_pct" if j == 0 else "arm_pct"]
    bars = axs[0].bar(
        np.arange(2) + 0.18 * (2 * j - 1), y, 0.34, color=col[tag], label=tag
    )
    axs[0].bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
axs[0].set_xticks([0, 1], ["P (402)", "R (168)"])
axs[0].set_ylim(0, 28)
axs[0].set_title("A   Independent Avg@8 (%)")
axs[0].legend(loc="upper left")
s = (
    csv("stratum_contrasts")
    .iloc[:3]
    .rename(columns={"difference_pp": "pp", "lo_pp": "lo", "hi_pp": "hi"})
)
forest(axs[1], s, ["Avg", "Pass", "Two-hit"], [teal] * 3, "B   Interaction, P minus R")
q = (
    csv("subgroup_analysis")
    .query("group=='quartile'")
    .rename(columns={"A_minus_E": "pp"})
)
forest(axs[2], q, ["Q1", "Q2", "Q3", "Q4"], [purple] * 4, "C   A2 minus E2 Avg@8")
finish(
    fig,
    7,
    "B: difference of D2−C2 effects. C: post-fork E2 weight quartiles, low to high, 368 matched Zero questions. Intervals are exploratory.",
    left=0.055,
    gap=0.4,
)

fig, axs = layout(
    8, "Independent success transitions from Shared R1", 1, 4, h=3.85, w=11
)
for j, (d, k) in enumerate(
    [("Zero", 8), ("Mixed", 4), ("All-correct", 4), ("Omni", 8)]
):
    t = csv("transition_analysis").query("domain==@d").set_index("arm").loc[arms]
    raw = t[["zero_one", "zero_repeat", "stronger", "regressed", "lost_perfect"]].values
    denom = t[["R1_zero", "R1_zero", "R1_success", "R1_success", "R1_perfect"]].values
    rel = raw / np.maximum(denom, 1)
    matrix(
        axs[j],
        raw,
        rel,
        ["0→1", "0→2+", "Up", "Lost", "<K"],
        arms if j == 0 else [""] * 5,
        "d",
    )
    axs[j].tick_params(axis="x", labelsize=8)
    axs[j].set_title(d + f"   K={k}", pad=34)
finish(
    fig,
    8,
    "Counts. Color = fraction of eligible R1 questions. Up / Lost start with ≥1 success. <K starts at K/K and can overlap Lost. All-correct has no R1 zeros.",
    left=0.062,
    gap=0.09,
    top=1.22,
    bottom=0.53,
)
