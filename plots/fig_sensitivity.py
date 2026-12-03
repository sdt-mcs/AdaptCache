#!/usr/bin/env python3
"""Fig. 7 (fig5_sensitivity_v2.pdf): (a) completion over delta x W, (b) completion and H-P timeout
over Delta_w. The default cell (delta=0.05, W=100, Delta_w=0.10) comes from the main runs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from common import summary, val, savefig

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 12})
DELTA = [0.01, 0.03, 0.05, 0.10, 0.20]
WIN = [50, 100, 150, 200]
DW = [0.02, 0.05, 0.10, 0.20, 0.30]


def key_dW(d, W):
    return "adaptcache_default" if (d, W) == (0.05, 100) else f"adaptcache_d{d}_W{W}"


def key_dw(dw):
    return "adaptcache_default" if dw == 0.10 else f"adaptcache_dw{dw}"


def main():
    S = summary()["sens"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    H = np.array([[val(S, key_dW(d, W), "completion")[0] for W in WIN] for d in DELTA])
    cmap = LinearSegmentedColormap.from_list("p", ["#D73027", "#FDAE61", "#FFFFBF", "#A6D96A", "#1A9641"])
    im = a.imshow(H, cmap=cmap, aspect="auto", vmin=np.nanmin(H), vmax=np.nanmax(H))
    for i in range(len(DELTA)):
        for j in range(len(WIN)):
            a.text(j, i, f"{H[i, j]:.1f}", ha="center", va="center", fontsize=12, fontweight="bold")
    i0, j0 = DELTA.index(0.05), WIN.index(100)
    a.add_patch(plt.Rectangle((j0 - 0.5, i0 - 0.5), 1, 1, lw=3, edgecolor="#00509E", facecolor="none"))
    a.set_xticks(range(len(WIN)))
    a.set_xticklabels(WIN)
    a.set_yticks(range(len(DELTA)))
    a.set_yticklabels(DELTA)
    a.set_ylabel("Decay factor $\\delta$", fontweight="bold")
    a.set_xlabel("Window size $W$\n(a) Completion rate (%) vs. $\\delta$ and $W$", fontweight="bold")
    plt.colorbar(im, ax=a, fraction=0.046, pad=0.04).set_label("Completion (%)", rotation=270, labelpad=16)
    x = np.arange(len(DW))
    c = np.array([val(S, key_dw(d), "completion") for d in DW])
    t = np.array([val(S, key_dw(d), "hp_timeout") for d in DW])
    b2 = b.twinx()
    b.errorbar(x, c[:, 0], yerr=c[:, 1], color="#00509E", marker="o", lw=2.4, capsize=3, label="Completion")
    b2.errorbar(x, t[:, 0], yerr=t[:, 1], color="#C1272D", marker="s", ls="--", lw=2.4, capsize=3,
                label="H-P timeout")
    for i in range(len(DW)):
        b.text(x[i], c[i, 0] + c[i, 1], f"{c[i, 0]:.1f}", ha="center", va="bottom", color="#00509E",
               fontweight="bold", fontsize=10.5)
        b2.text(x[i], t[i, 0] + t[i, 1], f"{t[i, 0]:.1f}", ha="center", va="bottom", color="#C1272D",
                fontweight="bold", fontsize=10.5)
    b.axvline(DW.index(0.10), color="#555555", ls=":", lw=1.5)
    b.set_xticks(x)
    b.set_xticklabels(DW)
    b.set_ylabel("Completion rate (%)", color="#00509E", fontweight="bold")
    b2.set_ylabel("High-priority timeout (%)", color="#C1272D", fontweight="bold")
    b.set_xlabel("Adjustment step $\\Delta_w$\n(b) Completion and H-P timeout vs. $\\Delta_w$", fontweight="bold")
    h1, l1 = b.get_legend_handles_labels()
    h2, l2 = b2.get_legend_handles_labels()
    b.legend(h1 + h2, l1 + l2, loc="lower center")
    b.grid(axis="y", alpha=0.3, ls="--")
    fig.tight_layout()
    savefig(fig, "fig5_sensitivity_v2")


if __name__ == "__main__":
    main()
