"""Paper figures for the FI-2010 results section (CPU only, reads committed JSON).

Fig. 1  routing curves: test macro-F1 vs realised routed share, per horizon (mean over 5 seeds).
Fig. 2  confidence hybrid minus always-on heavy path, per horizon and target fraction (95% CI across seeds).

Usage:  python scripts/make_fi2010_figures.py [data dir, default experiments/exp_B_hybrid_fi2010]   ->  docs/paper/figures/fig_*.{png,pdf}
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "experiments" / "exp_B_hybrid_fi2010"
OUT = ROOT / "docs" / "paper" / "figures"
SUFFIX = sys.argv[2] if len(sys.argv) > 2 else ""   # e.g. "_futurelabels" to keep the published-label figures
HORIZONS = (10, 20, 50)
SEEDS = range(5)

# Categorical slots in fixed order (reference palette, light mode); markers give a second encoding.
ROUTERS = [  # key, label, colour, marker
    ("confidence_cascade", "Confidence cascade", "#257de0", "o"),
    ("benefit_head_valfit", "Benefit head", "#00b894", "s"),
    ("learned_gate", "Learned gate", "#f47230", "^"),
    ("rolling_vol", "Rolling volatility", "#f2a600", "D"),
]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def mean_curve(studies, get):
    curves = [get(s) for s in studies]
    n = min(len(c) for c in curves)
    x = np.mean([[p["routed"] for p in c[:n]] for c in curves], axis=0)
    y = np.mean([[p["macro_f1"] for p in c[:n]] for c in curves], axis=0)
    return x, y


def fig_routing_curves():
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), constrained_layout=True)
    for ax, h in zip(axes, HORIZONS):
        st = [json.load(open(B / f"seed_study_k{h}_s{s}.json")) for s in SEEDS]
        heavy = np.mean([d["test_dense_heavy_f1"]["point"] for d in st])
        cheap = np.mean([d["test_cheap_f1"]["point"] for d in st])
        x, y = mean_curve(st, lambda d: d["oracle_test_curve"])
        m = x <= 0.5
        ax.plot(x[m] * 100, y[m], color=INK2, lw=1.2, ls=":", label="Oracle (uses test labels)")
        x, y = mean_curve(st, lambda d: d["routers"]["random"]["test_curve"])
        m = x <= 0.5
        ax.plot(x[m] * 100, y[m], color=INK2, lw=1.5, ls="--", label="Random")
        for key, label, col, mk in ROUTERS:
            x, y = mean_curve(st, lambda d, k=key: d["routers"][k]["test_curve"])
            m = x <= 0.5
            ax.plot(x[m] * 100, y[m], color=col, lw=2, marker=mk, ms=4, markevery=2, label=label)
        ax.axhline(heavy, color=INK, lw=1, ls="-.", label="Heavy path, always on")
        ax.set_title(f"k = {h}   (SNN alone {cheap:.3f}, heavy {heavy:.3f})", color=INK, fontsize=9)
        ax.set_xlabel("Windows routed to heavy path (%)")
        ax.set_xlim(0, 50)
    axes[0].set_ylabel("Test macro-F1 (mean of 5 seeds)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.1), fontsize=8)
    return fig


def fig_hybrid_vs_heavy():
    fig, ax = plt.subplots(figsize=(5, 3), constrained_layout=True)
    fracs = (10, 20, 30)
    shades = ("#9cc3f0", "#257de0", "#0f4f99")  # one hue, light -> dark = larger target
    width = 0.22
    for i, f in enumerate(fracs):
        mean, lo, hi = [], [], []
        for h in HORIZONS:
            m = json.load(open(B / f"SEEDS_k{h}.json"))["metrics"][f"confidence_cascade_minus_dense_heavy_at_{f}pct"]
            mean.append(m["mean"]); lo.append(m["lo"]); hi.append(m["hi"])
        xs = np.arange(len(HORIZONS)) + (i - 1) * width
        mean, lo, hi = map(np.array, (mean, lo, hi))
        ax.errorbar(xs, mean, yerr=[mean - lo, hi - mean], fmt="o", ms=6, color=shades[i],
                    ecolor=shades[i], elinewidth=2, capsize=3, label=f"{f}% target")
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(range(len(HORIZONS)), [f"k = {h}" for h in HORIZONS])
    ax.set_ylabel("Hybrid − always-on heavy\n(macro-F1, 95% CI over 5 seeds)")
    ax.legend(title="Confidence cascade", fontsize=8, title_fontsize=8, loc="lower left")
    ax.grid(axis="x", visible=False)
    return fig


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in (("fig_routing_curves", fig_routing_curves), ("fig_hybrid_vs_heavy", fig_hybrid_vs_heavy)):
        fig = make()
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"{name}{SUFFIX}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("wrote", OUT / f"{name}{SUFFIX}.png")
