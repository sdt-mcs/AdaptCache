#!/usr/bin/env python3
"""Plot ablation results from the experiment summary."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from common import summary, val, savefig

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 12, "axes.linewidth": 1.3})
C = dict(primary="#00509E", secondary="#D46A54", tertiary="#5A9E8A", warning="#C1272D",
         light_warning="#FFB6B6", purple="#6B4C9A", gray="#4A4A4A", yellow="#E8A628")
VAR = ["adaptcache", "fixed", "nodiv", "noprio", "iql", "nodual"]
LAB = ["ADAPT\nCACHE", "w/o\nAdaptive", "w/o\nDiversity", "w/o\nPriority", "w/o\nCoord", "w/o\nDual-link"]
TREND_COL = ["primary", "secondary", "tertiary", "purple", "warning", "yellow"]


def twin_bars(ax, a_metric, b_metric, a_lab, b_lab, ca, cb, S, scale_b=1.0, fmt_a="{:.1f}", fmt_b="{:.1f}"):
    x = np.arange(len(VAR))
    w = 0.36
    A = np.array([val(S, v, a_metric) for v in VAR])
    B = np.array([val(S, v, b_metric) for v in VAR])
    ax.bar(x - w / 2, A[:, 0], w, yerr=A[:, 1], color=C[ca], label=a_lab, edgecolor="white", capsize=2)
    ax2 = ax.twinx()
    ax2.bar(x + w / 2, B[:, 0] * scale_b, w, yerr=B[:, 1] * scale_b, color=C[cb], label=b_lab,
            edgecolor="white", capsize=2)
    for i in range(len(VAR)):
        ax.text(i - w / 2, A[i, 0] + A[i, 1], fmt_a.format(A[i, 0]), ha="center", va="bottom",
                fontsize=9.5, fontweight="bold", color=C[ca])
        ax2.text(i + w / 2, (B[i, 0] + B[i, 1]) * scale_b, fmt_b.format(B[i, 0]), ha="center",
                 va="bottom", fontsize=9.5, fontweight="bold", color=C[cb])
    for a_, arr, sc in ((ax, A, 1.0), (ax2, B, scale_b)):
        lo, hi = np.nanmin(arr[:, 0]) * sc, np.nanmax(arr[:, 0] + arr[:, 1]) * sc
        a_.set_ylim(max(0, lo - 0.6 * (hi - lo + 1e-9)), hi + 0.35 * (hi - lo + 1e-9))
    ax.set_ylabel(a_lab, color=C[ca], fontweight="bold")
    ax2.set_ylabel(b_lab, color=C[cb], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(LAB, fontsize=10)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=10)
    ax.grid(axis="y", alpha=0.3)


def main():
    SA = summary()["ablation"]
    S = SA["medium"]
    fig = plt.figure(figsize=(21, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.38)
    ax = fig.add_subplot(gs[0, 0])
    twin_bars(ax, "completion", "latency", "Completion Rate (%)", "Latency (s)", "primary", "secondary", S,
              fmt_b="{:.2f}")
    ax.set_xlabel("(a) Completion Rate & Latency", fontweight="bold")
    # (b) completion vs load
    ax = fig.add_subplot(gs[0, 1])
    loads = ["low", "medium", "high"]
    for v, lab, ck in zip(VAR, LAB, TREND_COL):
        y = [val(SA[l], v, "completion")[0] for l in loads]
        ax.plot(range(3), y, marker="o", lw=3.2 if v == "adaptcache" else 2.2,
                ls="-" if v == "adaptcache" else "--", color=C[ck], label=lab.replace("\n", " "))
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Low\n($\\lambda\\times$0.5)", "Medium\n($\\lambda\\times$1.0)", "High\n($\\lambda\\times$1.5)"])
    ax.set_ylabel("Completion Rate (%)", fontweight="bold")
    ax.legend(fontsize=9.5, loc="lower left")
    ax.grid(alpha=0.3)
    ax.set_xlabel("(b) Completion Rate vs. Load Level", fontweight="bold")
    # (c) failure split: share of all tasks failing, by priority class
    ax = fig.add_subplot(gs[0, 2])
    x = np.arange(len(VAR))
    hp = np.array([val(S, v, "hp_fail_share")[0] for v in VAR])
    lp = np.array([val(S, v, "lp_fail_share")[0] for v in VAR])
    ax.bar(x, hp, 0.7, color=C["warning"], label="High priority ($P\\geq4$)", edgecolor="white")
    ax.bar(x, lp, 0.7, bottom=hp, color=C["light_warning"], label="Low priority", edgecolor="white")
    for i in range(len(VAR)):
        ax.text(i, hp[i] + lp[i], f"{hp[i] + lp[i]:.1f}%", ha="center", va="bottom", fontsize=10,
                fontweight="bold", color=C["gray"])
    ax.set_ylim(0, np.nanmax(hp + lp) * 1.35)
    ax.set_xticks(x)
    ax.set_xticklabels(LAB, fontsize=10)
    ax.set_ylabel("Failed tasks (% of all tasks)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.set_xlabel("(c) Priority-Aware Timeout", fontweight="bold")
    # (d) hit rate & similarity
    ax = fig.add_subplot(gs[1, 0])
    twin_bars(ax, "hit_rate", "jaccard", "Cache Hit Rate (%)", "Cache Similarity", "tertiary", "purple", S,
              fmt_b="{:.2f}")
    ax.set_xlabel("(d) Cache Hit Rate & Similarity", fontweight="bold")
    # (e) load std & coverage
    ax = fig.add_subplot(gs[1, 1])
    twin_bars(ax, "load_std", "coverage", "Load Std", "Coverage (%)", "secondary", "tertiary", S,
              fmt_a="{:.2f}")
    ax.set_xlabel("(e) Load Balance & Coverage", fontweight="bold")
    # (f) heatmap of normalized scores
    ax = fig.add_subplot(gs[1, 2])
    rows = [("completion", False, "{:.1f}"), ("hit_rate", False, "{:.1f}"), ("latency", True, "{:.2f}"),
            ("hp_timeout", True, "{:.1f}"), ("load_std", True, "{:.2f}")]
    M, T = [], []
    for metric, inv, f in rows:
        v = np.array([val(S, x_, metric)[0] for x_ in VAR])
        sc = (v - v.min()) / (v.max() - v.min() + 1e-12) * 100
        M.append(100 - sc if inv else sc)
        T.append([f.format(z) for z in v])
    cmap = LinearSegmentedColormap.from_list("a", ["#D73027", "#FDAE61", "#FFFFBF", "#A6D96A", "#1A9641"])
    im = ax.imshow(np.array(M), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(VAR)):
            ax.text(j, i, T[i][j], ha="center", va="center", fontsize=10, fontweight="bold",
                    color="white" if M[i][j] < 30 or M[i][j] > 70 else "#2C3E50")
    ax.set_xticks(range(len(VAR)))
    ax.set_xticklabels([l.replace("\n", "\n") for l in LAB], fontsize=9.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(["Completion", "Hit Rate", "Latency", "H-P Timeout", "Load Std"])
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Relative score (0 = worst, 100 = best)", rotation=270, labelpad=16)
    ax.set_xlabel("(f) Performance Heatmap", fontweight="bold")
    savefig(fig, "fig4_ablation_extended")


if __name__ == "__main__":
    main()
