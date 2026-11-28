"""Log loading and plotting helpers."""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.environ.get("AC_RESULTS", os.path.join(ROOT, "results"))
LOGS = os.environ.get("AC_LOGS", os.path.join(ROOT, "logs"))
FIGS = os.environ.get("AC_FIGS", os.path.join(ROOT, "figs"))
os.makedirs(FIGS, exist_ok=True)

NAMES = {"adaptcache": "ADAPTCACHE", "fixed": "Fixed-Weight", "iql": "IQL", "template": "Template-RL",
         "seqdqn": "Sequential-DQN", "maddpg": "MADDPG", "mappo": "MAPPO", "random": "Random",
         "greedy": "Greedy", "rule": "Rule-Phase"}
COLORS = {"adaptcache": "#00509E", "seqdqn": "#D95F02", "iql": "#7570B3", "fixed": "#1B9E77",
          "greedy": "#E6AB02", "maddpg": "#A6761D", "random": "#888888", "rule": "#E7298A",
          "template": "#66A61E", "mappo": "#4D4D4D"}


def summary():
    p = os.path.join(RESULTS, "summary.json")
    if not os.path.exists(p):
        sys.exit("run `python stats.py` first: " + p)
    return json.load(open(p))


def val(sm, meth, metric):
    d = sm.get(meth, {}).get(metric)
    return (d["mean"], d["ci"]) if d else (np.nan, np.nan)


def train_curves(exp, meth, key="probe_reward"):
    """-> episodes, array [n_seeds, n_points] of `key` from train.jsonl."""
    runs = []
    for f in sorted(glob.glob(os.path.join(LOGS, exp, meth, "seed*", "train.jsonl"))):
        rows = [json.loads(l) for l in open(f)]
        pts = [(r["ep"], r[key]) for r in rows if key in r]
        if pts:
            runs.append(pts)
    if not runs:
        return None, None
    n = min(len(r) for r in runs)
    ep = np.array([p[0] for p in runs[0][:n]])
    return ep, np.array([[p[1] for p in r[:n]] for r in runs])


def convergence_episode(rewards, win=200, tol=0.01):
    """First episode e at which the mean reward of the last `win` episodes differs
    from the preceding `win` episodes by less than `tol` (relative)."""
    r = np.asarray(rewards, float)
    for e in range(2 * win, len(r) + 1):
        a, b = r[e - win:e].mean(), r[e - 2 * win:e - win].mean()
        if abs(a - b) <= tol * abs(a):
            return e
    return None


def savefig(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"{name}.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", os.path.join(FIGS, name))
