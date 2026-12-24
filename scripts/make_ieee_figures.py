"""Figures for docs/paper/ieee/main.tex. CPU only; reads finished result JSONs, trains nothing.

Usage:  python scripts/make_ieee_figures.py <experiments/exp_B_hybrid_fi2010 of the branch that holds the results>
Writes: docs/paper/ieee/figures/*.pdf (and .png previews)
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B = Path(sys.argv[1]); D = B / "futurelabels_f40"
OUT = ROOT / "docs" / "paper" / "ieee" / "figures"
H = (10, 20, 50); SEEDS = range(5); T975 = 2.776445   # Student t, 4 d.o.f.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titlesize": 9})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig); print("wrote", name)


def label_timing():
    d = json.load(open(B / "PRICE_HISTORY_BASELINE.json"))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.95), sharey=True, constrained_layout=True)
    for ax, k in zip(axes, H):
        ax.axvspan(-4.6, 0.5, color="#f3f3f3", lw=0)
        for key, dx, c, lab in ((f"fi2010_setup2_k{k}", -.19, ORANGE, "Published labels"),
                                (f"fi2010_setup2_future_labels_k{k}", .19, BLUE, "Future-only labels")):
            v = d[key]["label_vs_move"]; ls = sorted(map(int, v))
            ax.bar([l + dx for l in ls], [v[str(l)] for l in ls], width=.34, color=c, label=lab)
        ax.axhline(0, color=INK2, lw=.6); ax.set_title(f"$k={k}$"); ax.set_xlim(-4.6, 7.6); ax.set_ylim(-.2, 1.09)
        ax.set_xticks(range(-4, 8, 2)); ax.set_xlabel(r"Move offset $\ell$ (records)"); ax.grid(axis="x", visible=False)
        ax.text(-4.4, 1.0, "already seen", color=INK2, fontsize=7.5); ax.text(7.4, 1.0, "future", color=INK2, fontsize=7.5, ha="right")
    axes[0].set_ylabel("Correlation with label")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, "fig_label_timing")


def routing_curves():
    R = [("confidence_cascade", "Confidence (ours)", BLUE, "o"), ("benefit_head_valfit", "Benefit head", ORANGE, "s"),
         ("learned_gate", "Trained gate", AQUA, "^"), ("rolling_vol", "Rolling volatility", YELLOW, "D")]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), constrained_layout=True)
    for ax, k in zip(axes, H):
        st = [json.load(open(D / f"seed_study_k{k}_s{s}.json")) for s in SEEDS]
        def curve(key):
            c = [d["routers"][key]["test_curve"] for d in st]
            assert len({tuple(p["target_fraction"] for p in q) for q in c}) == 1
            x = np.mean([[p["routed"] for p in q] for q in c], 0) * 100
            y = np.mean([[p["macro_f1"] for p in q] for q in c], 0); m = x <= 50
            return x[m], y[m]
        ax.axhline(np.mean([d["test_dense_heavy_f1"]["point"] for d in st]), color=INK, lw=.9, ls="-.", label="Heavy path, always on")
        ax.plot(*curve("random"), color=INK2, lw=1.2, ls="--", label="Random")
        for key, lab, c, mk in R[::-1]:
            ax.plot(*curve(key), color=c, lw=1.5, marker=mk, ms=3.6, mec="white", mew=.4, markevery=2, label=lab)
        ax.set_title(f"$k={k}$"); ax.set_xlabel("Windows routed (%)"); ax.set_xlim(0, 50)
    axes[0].set_ylabel("Test macro-F1")
    h, l = axes[0].get_legend_handles_labels(); o = [5, 4, 3, 2, 1, 0]
    fig.legend([h[i] for i in o], [l[i] for i in o], loc="outside lower center", ncol=6, columnspacing=1.2, handlelength=2)
    save(fig, "fig_routing_curves")


def gains():
    acc = json.load(open(D / "HYBRID_ACC.json")); shades = {10: "#9cc3f0", 20: BLUE, 30: "#0f4f99"}
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.2), sharey=True, constrained_layout=True)
    for i, f in enumerate((10, 20, 30)):
        for j, k in enumerate(H):
            v = np.array([p[f"confidence_{f}pct"]["macro_f1"] - p["cheap"]["macro_f1"] for p in acc[f"k{k}"]["per_seed"].values()])
            half = T975 * v.std(ddof=1) / math.sqrt(len(v))
            m = json.load(open(D / f"SEEDS_k{k}.json"))["metrics"][f"confidence_cascade_minus_dense_heavy_at_{f}pct"]
            for ax, mu, lo, hi in ((axes[0], v.mean(), v.mean() - half, v.mean() + half), (axes[1], m["mean"], m["lo"], m["hi"])):
                ax.errorbar(j + (i - 1) * .24, mu, yerr=[[mu - lo], [hi - mu]], fmt="os^"[i], ms=4, color=shades[f],
                            elinewidth=1.3, capsize=2, label=f"{f}% target" if j == 0 else None)
    for ax, t in zip(axes, ("vs. spiking network", "vs. heavy path")):
        ax.axhline(0, color=INK, lw=.8); ax.set_title(t); ax.set_xticks(range(3), [f"$k={k}$" for k in H]); ax.grid(axis="x", visible=False)
        ax.set_xlim(-.5, 2.5)
    axes[0].set_ylabel("Hybrid gain in macro-F1")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, columnspacing=1, handletextpad=.3)
    save(fig, "fig_hybrid_gain")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    label_timing(); routing_curves(); gains()
