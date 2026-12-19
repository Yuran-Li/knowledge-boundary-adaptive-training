"""Publication figures using the paired denominators in the archived CSV tables."""

import csv
from analyze import TARGET, K, BUDGETS, np
import os

os.environ.setdefault("MPLCONFIGDIR", str(TARGET.parent / "plot-cache"))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#B8C7D0",
        "axes.labelcolor": "#254355",
        "axes.titlecolor": "#102F43",
        "axes.titleweight": "bold",
        "text.color": "#102F43",
        "xtick.color": "#365264",
        "ytick.color": "#365264",
        "axes.axisbelow": True,
        "grid.color": "#DCE5EB",
        "grid.linewidth": 0.7,
        "xtick.major.size": 3,
        "ytick.major.size": 0,
    }
)
NAMES = {
    "P": "Persistent zero (P)",
    "Mixed": "Mixed",
    "All-correct": "All-correct",
    "Numina": "Numina overall",
    "Omni": "Omni validation",
}
BLUE = "#246799"
RED = "#C14C29"
TEAL = "#007A73"
ARMS = [("C2", BLUE, "o"), ("G2", RED, "D")]


def table(name):
    with (TARGET / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def finish(fig, stem):
    out = TARGET / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        path = out / (stem + "." + ext)
        if path.exists():
            assert path.stat().st_size > 10000
            continue
        tmp = path.with_suffix(".partial." + ext)
        fig.savefig(
            tmp, dpi=320, bbox_inches="tight", pad_inches=0.16, facecolor="white"
        )
        tmp.replace(path)
    plt.close(fig)


def header(fig, title, note):
    fig.text(0.018, 0.965, title, weight="bold", size=16, va="top")
    fig.text(0.018, 0.895, note, size=10, color="#526C7D", va="top")


def legend(fig):
    handles = [
        Line2D([0], [0], marker=m, color=c, label=a, ms=6, lw=2) for a, c, m in ARMS
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.98),
        ncol=2,
        frameon=False,
    )


def endpoints(stats):
    fig, axs = plt.subplots(1, 5, figsize=(13, 4.7))
    fig.subplots_adjust(left=0.05, right=0.985, wspace=0.49, bottom=0.19, top=0.695)
    header(
        fig,
        "Accuracy before and after continuation",
        "Mean correctness (%) on paired questions. Each panel has its own vertical scale.",
    )
    legend(fig)
    for ax, (g, title) in zip(axs, NAMES.items()):
        r = stats[g]
        ys = [float(r[a[0] + str(b)]) for a, _, _ in ARMS for b in (4096, 8192)]
        span = max(max(ys) - min(ys), 0.6)
        ax.set_ylim(max(0, min(ys) - span * 0.36), min(100, max(ys) + span * 0.36))
        ax.set_xlim(-0.42, 1.42)
        ax.set_title(f"{title}\nAvg@{K[g]}  ·  n = {r['N']}", fontsize=10.5, pad=11)
        for i, (a, c, m) in enumerate(ARMS):
            y = ys[i * 2 : i * 2 + 2]
            ax.plot([0, 1], y, color=c, marker=m, lw=2, ms=6)
            for j, val in enumerate(y):
                higher = val >= ys[(1 - i) * 2 + j] if i == 0 else val > ys[j]
                ax.annotate(
                    f"{val:.2f}",
                    (j, val),
                    xytext=(-5 if j == 0 else 5, 9 if higher else -15),
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.94),
                    textcoords="offset points",
                    ha="center",
                    color=c,
                    fontsize=9,
                    weight="bold",
                )
        ax.set_xticks([0, 1], ["4,096", "8,192"])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="y")
        ax.tick_params(labelsize=9)
    fig.text(0.52, 0.055, "Maximum response tokens", ha="center", size=10)
    finish(fig, "01_performance")


def curves():
    data = table("budget_curves")
    fig, axs = plt.subplots(2, 3, figsize=(12, 7.3))
    fig.subplots_adjust(
        left=0.064, right=0.98, bottom=0.105, top=0.79, hspace=0.52, wspace=0.28
    )
    header(
        fig,
        "Accuracy across response budgets",
        "Exploratory prefixes from each single trajectory. Panel F shows actual mean generation cost for Numina.",
    )
    legend(fig)
    for ax, g, letter in zip(axs.flat, [*NAMES, "Numina"], "ABCDEF"):
        cost = letter == "F"
        for a, c, m in ARMS:
            rows = [r for r in data if r["arm"] == a and r["group"] == g]
            assert [int(r["budget"]) for r in rows] == list(BUDGETS)
            ys = [float(r["mean_tokens" if cost else "avg_pct"]) for r in rows]
            ax.plot(BUDGETS, ys, marker=m, ms=5, lw=2, label=a, color=c)
        ax.set_title(
            letter
            + "   "
            + ("Numina  ·  mean tokens" if cost else f"{NAMES[g]}  ·  Avg@{K[g]} (%)"),
            loc="left",
            size=11,
            pad=9,
        )
        ax.set_xticks(BUDGETS, [f"{b:,}" for b in BUDGETS])
        ax.tick_params(labelsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(y=0.14)
        ax.grid(axis="y")
    fig.text(0.5, 0.025, "Maximum response tokens", ha="center")
    finish(fig, "02_budget_curves")


def outcomes():
    data = [r for r in table("truncation_recovery") if r["group"] == "AllCached"]
    cols = [
        "correct_stop",
        "correct_cap",
        "wrong_stop",
        "unparsed_stop",
        "wrong_cap",
        "unknown",
    ]
    names = [
        "Correct · EOS",
        "Correct · cap",
        "Parsed error · EOS",
        "Unparsed · EOS",
        "Error / unparsed · cap",
        "Unknown",
    ]
    colors = ["#00796F", "#7BC6B4", "#DB993F", "#965839", "#943650", "#BCC6D1"]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    fig.subplots_adjust(top=0.74, bottom=0.21, left=0.26, right=0.84)
    header(
        fig,
        "What happened to truncated responses?",
        "All continuation requests, including ungradable references. Percentages use the full count for each model.",
    )
    y = np.arange(len(cols))
    height = 0.31
    for j, r in enumerate(data):
        vals = [100 * int(r[k]) / int(r["total"]) for k in cols]
        bar = ax.barh(
            y + (j - 0.5) * height,
            vals,
            height * 0.88,
            color=colors,
            alpha=1 if j == 1 else 0.55,
        )
        for i, (p, v) in enumerate(zip(bar, vals)):
            ax.text(
                v + 0.55,
                p.get_y() + height * 0.43,
                f"{r['arm']}   {v:.2f}%   ({int(r[cols[i]]):,})",
                va="center",
                fontsize=9,
            )
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.set_xlim(0, max(40, ax.get_xlim()[1]))
    ax.set_xlabel("Share of original truncations (%)", labelpad=9)
    fig.text(
        0.022,
        0.047,
        "C2  n = 3,437     /     G2  n = 3,787      ·      A response ending with EOS at the token cap counts as naturally terminated.",
        size=9,
        color="#526C7D",
    )
    finish(fig, "03_recovery_outcomes")


def forest(stats):
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    fig.subplots_adjust(top=0.72, bottom=0.19, left=0.198, right=0.965, wspace=0.15)
    header(
        fig,
        "Acquisition, retention and external validation",
        "Paired differences in percentage points with 95% question-bootstrap intervals. Positive values favor G2.",
    )
    y = np.arange(len(NAMES))
    for ax in axs:
        ax.axvline(0, c="#506574", ls="--", lw=1)
        ax.grid(axis="x")
        ax.yaxis.set_ticks(y, list(NAMES.values()))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.margins(x=0.1, y=0.16)
    for i, (ax, cols) in enumerate(
        zip(
            axs,
            [
                [("gap4096", BLUE, "o", "4,096"), ("gap8192", RED, "D", "8,192")],
                [("recovery", TEAL, "s", "Recovery")],
            ],
        )
    ):
        ax.set_title(
            ["G2 − C2 at each response budget", "Change in the gap"][i],
            loc="left",
            size=11,
            pad=12,
        )
        for j, (key, col, m, label) in enumerate(cols):
            x, lo, hi = np.array(
                [[float(stats[g][key + s]) for g in NAMES] for s in ["", "_lo", "_hi"]]
            )
            ax.errorbar(
                x,
                y + (j - 0.5) * 0.28 if i == 0 else y,
                xerr=[x - lo, hi - x],
                fmt=m,
                c=col,
                ms=6,
                lw=1.8,
                capsize=3,
                label=label,
            )
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, ncol=2
        )
    axs[0].invert_yaxis()
    finish(fig, "04_acquisition_retention")


def plot():
    stats = {
        r["group"]: r for r in table("overall_performance") if r["metric"] == "avg"
    }
    endpoints(stats)
    curves()
    outcomes()
    forest(stats)


if __name__ == "__main__":
    plot()
