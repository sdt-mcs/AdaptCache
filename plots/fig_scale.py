#!/usr/bin/env python3
"""New figure (fig_scale.pdf): completion and H-P timeout vs. number of UAVs (devices scaled with M),
plus training wall time; medium load."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import summary, val, NAMES, COLORS, savefig

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titleweight": "bold"})
METHODS = ["rule", "template", "iql", "mappo", "adaptcache"]


def main():
    S = summary()["scale"]
    Ms = sorted(int(k.split("M")[1]) for k in S)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, metric, lab in zip(axes, ["completion", "hp_timeout", "train_time_s"],
                               ["Task completion (%)", "High-priority timeout (%)", "Training time (h)"]):
        for m in METHODS:
            v = np.array([val(S[f"scale_M{M}"], m, metric) for M in Ms])
            if np.all(np.isnan(v[:, 0])):
                continue
            k = 1 / 3600 if metric == "train_time_s" else 1
            ax.errorbar(Ms, v[:, 0] * k, yerr=v[:, 1] * k, marker="o", capsize=3, color=COLORS[m],
                        lw=2.6 if m == "adaptcache" else 1.8, label=NAMES[m])
        ax.set_xticks(Ms)
        ax.set_xlabel("Number of UAVs $M$ ($N$ scaled with $M$)")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3, ls="--")
    axes[0].legend()
    axes[0].set_title("(a) Completion")
    axes[1].set_title("(b) High-priority timeout")
    axes[2].set_title("(c) Training cost")
    fig.tight_layout()
    savefig(fig, "fig_scale")


if __name__ == "__main__":
    main()
