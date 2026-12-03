#!/usr/bin/env python3
"""Fig. 4 (fig2_auxiliary_v5_Final.pdf): (a) UAV energy by load, (b) training convergence.
Curves are greedy-policy probe rewards logged every `probe_every` episodes during training
(mean +/- 95% CI over seeds); convergence points are computed from the per-episode training
reward with plots.common.convergence_episode."""
import json
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from scipy import stats as st

from common import summary, val, NAMES, COLORS, savefig, train_curves, convergence_episode, LOGS

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11.5, "axes.labelsize": 13,
                     "axes.titlesize": 14, "axes.titleweight": "bold"})
METHODS = ["random", "greedy", "rule", "seqdqn", "fixed", "template", "iql", "maddpg", "mappo", "adaptcache"]
CURVES = ["adaptcache", "mappo", "maddpg", "iql"]
LOADS = ["low", "medium", "high"]


def conv_points(meth):
    out = []
    for f in sorted(glob.glob(os.path.join(LOGS, "main", meth, "seed*", "train.jsonl"))):
        r = [json.loads(l)["reward"] for l in open(f)]
        e = convergence_episode(r)
        if e is not None:
            out.append(e)
    return out


def main():
    S = summary()["main"]
    fig = plt.figure(figsize=(17, 7))
    gs = fig.add_gridspec(1, 2, wspace=0.22, left=0.06, right=0.98, top=0.90, bottom=0.12)
    # (a) energy
    ax = fig.add_subplot(gs[0, 0])
    methods = [m for m in METHODS if m in S["medium"]]
    n = len(methods)
    w = 0.8 / n
    x = np.arange(3)
    for i, m in enumerate(methods):
        mu = [val(S[l], m, "energy_kj")[0] for l in LOADS]
        ci = [val(S[l], m, "energy_kj")[1] for l in LOADS]
        ax.bar(x + (i - (n - 1) / 2) * w, mu, w, yerr=ci, capsize=1.5, color=COLORS[m], zorder=3,
               error_kw=dict(lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels([l.capitalize() for l in LOADS])
    ax.set_ylabel("Energy Consumption (kJ)", fontweight="bold")
    ax.set_xlabel("Load Level", fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--", zorder=0)
    ax.set_title("(a) UAV Energy Consumption (Flight + Computation)", pad=12)
    ax.legend(handles=[mpatches.Patch(color=COLORS[m], label=NAMES[m]) for m in methods],
              loc="upper left", ncol=2, fontsize=10, frameon=True)
    top = max(val(S[l], m, "energy_kj")[0] for l in LOADS for m in methods)
    ax.set_ylim(0, top * 1.35)
    # (b) convergence
    ax = fig.add_subplot(gs[0, 1])
    curves = {}
    for m in CURVES:
        ep, Y = train_curves("main", m)
        if ep is not None:
            curves[m] = (ep, Y)
    lo = min(Y.mean(0).min() for _, Y in curves.values())
    hi = max(Y.mean(0).max() for _, Y in curves.values())
    for m, (ep, Y) in curves.items():
        Z = (Y - lo) / (hi - lo)
        mu = Z.mean(0)
        h = st.t.ppf(0.975, max(len(Z) - 1, 1)) * Z.std(0, ddof=1) / np.sqrt(len(Z)) if len(Z) > 1 else 0 * mu
        ax.plot(ep, mu, color=COLORS[m], lw=2.6 if m == "adaptcache" else 2.0, label=NAMES[m])
        ax.fill_between(ep, mu - h, mu + h, color=COLORS[m], alpha=0.15, lw=0)
        cp = conv_points(m)
        if cp:
            e = float(np.median(cp))
            ax.axvline(e, color=COLORS[m], ls="--", lw=1.2, alpha=0.6)
            ax.text(e, 1.02, f"{e:.0f}", color=COLORS[m], ha="center", fontsize=9.5, fontweight="bold")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Training Episodes", fontweight="bold")
    ax.set_ylabel("Greedy-policy Reward (normalized)", fontweight="bold")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="lower right", frameon=True)
    ax.set_title("(b) Training Convergence (dashed: median convergence episode)", pad=12)
    savefig(fig, "fig2_auxiliary_v5_Final")


if __name__ == "__main__":
    main()
