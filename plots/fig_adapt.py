#!/usr/bin/env python3
"""Fig. 5 (fig3_dynamic_scalability.pdf): (alpha, beta, gamma) of ADAPTCACHE around the two phase
transitions and around a burst at t=450, read from traces.npz of the main runs.
Mean over seeds, evaluation episodes and UAVs; 5-slot moving average; band = 95% CI over seeds."""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as st

from common import LOGS, savefig
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from acsim import scenario as S

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titleweight": "bold"})
COL = {"alpha": "#00509E", "beta": "#D95F02", "gamma": "#1B9E77"}


def load(prefix):
    per_seed = []
    for f in sorted(glob.glob(os.path.join(LOGS, "main", "adaptcache", "seed*", "traces.npz"))):
        z = np.load(f)
        eps = [z[k] for k in z.files if k.startswith(prefix)]       # each [3, T, M]
        if eps:
            per_seed.append(np.mean([e.mean(-1) for e in eps], 0))  # [3, T]
    return np.array(per_seed)                                       # [seeds, 3, T]


def smooth(y, k=5):
    return np.convolve(y, np.ones(k) / k, mode="same")


def band(ax, t, X, name):
    mu = smooth(X.mean(0))
    h = st.t.ppf(0.975, max(len(X) - 1, 1)) * X.std(0, ddof=1) / np.sqrt(len(X)) if len(X) > 1 else 0 * mu
    ax.plot(t, mu, color=COL[name], lw=2.2, label=f"$\\{name}$")
    ax.fill_between(t, mu - h, mu + h, color=COL[name], alpha=0.15, lw=0)


def main():
    P = load("phase")
    B = load("burst")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    b1, b2 = S.PHASE_BOUNDS
    for ax, (c, a, b) in zip(axes[:2], [(b1, "Team ingress", "Search operation"),
                                        (b2, "Search operation", "Shift rotation")]):
        lo, hi = c - 100, c + 100
        t = np.arange(lo, hi)
        for i, name in enumerate(["alpha", "beta", "gamma"]):
            band(ax, t, P[:, i, lo:hi], name)
        ax.axvline(c, color="#555555", ls=":", lw=1.5)
        ax.text(lo + 5, 0.93, a, fontsize=11, style="italic")
        ax.text(c + 5, 0.93, b, fontsize=11, style="italic")
        ax.set_xlabel("Time slot")
        ax.grid(alpha=0.3, ls="--")
    axes[0].set_ylabel("Weight value")
    axes[0].set_title("(a) Ingress $\\rightarrow$ search")
    axes[1].set_title("(b) Search $\\rightarrow$ rotation")
    if len(B):
        t0 = 450
        t = np.arange(-50, 150)
        for i, name in enumerate(["alpha", "beta", "gamma"]):
            band(axes[2], t, B[:, i, t0 - 50:t0 + 150], name)
        axes[2].axvspan(0, S.BURST_LEN, color="#C1272D", alpha=0.08)
        axes[2].text(2, 0.93, f"Burst ({S.BURST_MULT:.0f}$\\times$ UGV requests)", fontsize=11, style="italic")
        axes[2].set_xlabel("Slots relative to burst onset")
        axes[2].set_title("(c) Secondary-collapse alert burst")
        axes[2].grid(alpha=0.3, ls="--")
    axes[0].set_ylim(0, 1)
    axes[0].legend(loc="center left")
    savefig(fig, "fig3_dynamic_scalability")


if __name__ == "__main__":
    main()
