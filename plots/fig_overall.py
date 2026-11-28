#!/usr/bin/env python3
"""Plot task performance across methods and load levels."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from common import summary, val, NAMES, COLORS, savefig

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.labelsize": 14,
                     "axes.titlesize": 15, "axes.titleweight": "bold", "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "legend.fontsize": 12})

METHODS = ["random", "greedy", "rule", "seqdqn", "fixed", "template", "iql", "maddpg", "mappo", "adaptcache"]
LOADS = ["low", "medium", "high"]
PANELS = [("latency", "Average Latency (s)", "(a) Average Latency", True),
          ("completion", "Task Completion Rate (%)", "(b) Task Completion Rate", False),
          ("hit_rate", "Cache Hit Rate (%)", "(c) Cache Hit Rate", False),
          ("coverage", "Coverage Rate (%)", "(d) Coverage Rate", False),
          ("hp_timeout", "High-Priority Timeout (%)", "(e) High-Priority Timeout Rate", True),
          ("load_std", "Queue Length Std Dev", "(f) Load Balance (lower is better)", True)]


def main():
    S = summary()["main"]
    methods = [m for m in METHODS if m in S["medium"]]
    n = len(methods)
    width = 0.8 / n
    x = np.arange(len(LOADS))
    fig = plt.figure(figsize=(19, 11))
    gs = fig.add_gridspec(2, 3, hspace=0.28, wspace=0.25, left=0.06, right=0.98, top=0.88, bottom=0.08)
    for k, (metric, ylab, title, lower) in enumerate(PANELS):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        allv = []
        for i, m in enumerate(methods):
            mu = [val(S[l], m, metric)[0] for l in LOADS]
            ci = [val(S[l], m, metric)[1] for l in LOADS]
            allv += mu
            ax.bar(x + (i - (n - 1) / 2) * width, mu, width, yerr=ci, capsize=1.5,
                   color=COLORS[m], alpha=0.9, edgecolor="white", linewidth=0.4, zorder=3,
                   error_kw=dict(lw=0.8, zorder=4))
        lo, hi = np.nanmin(allv), np.nanmax(allv)
        pad = 0.15 * (hi - lo + 1e-9)
        ax.set_ylim(max(0, lo - 2 * pad) if not lower else 0, hi + 3 * pad)
        # annotate ADAPTCACHE at medium load; superlative only when it holds
        med = {m: val(S["medium"], m, metric)[0] for m in methods}
        a = med.get("adaptcache", np.nan)
        best = min(med.values()) if lower else max(med.values())
        tag = ("Lowest" if lower else "Highest") if np.isclose(a, best) else "ADAPTCACHE"
        unit = "s" if metric == "latency" else ("" if metric == "load_std" else "%")
        xa = x[1] + (methods.index("adaptcache") - (n - 1) / 2) * width
        ax.annotate(f"{tag}\n{a:.1f}{unit}" if metric != "latency" else f"{tag}\n{a:.2f}{unit}",
                    xy=(xa, a), xytext=(xa - 0.1, hi + 2.2 * pad),
                    arrowprops=dict(arrowstyle="->", color=COLORS["adaptcache"], lw=1.6),
                    fontsize=10.5, fontweight="bold", color=COLORS["adaptcache"], ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA",
                              edgecolor=COLORS["adaptcache"], lw=1.3))
        ax.set_ylabel(ylab, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([l.capitalize() for l in LOADS])
        ax.grid(axis="y", alpha=0.4, linestyle="--", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(title, pad=10)
    handles = [mpatches.Patch(color=COLORS[m], label=NAMES[m], alpha=0.9) for m in methods]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=True, edgecolor="#CCCCCC",
               bbox_to_anchor=(0.5, 0.97), fontsize=12, columnspacing=1.5)
    savefig(fig, "overall_final")


if __name__ == "__main__":
    main()
