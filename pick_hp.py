#!/usr/bin/env python3
"""Rank hyper-parameter settings of the `tune` sweep by the greedy-policy probe reward
over the last 300 training episodes, averaged over methods and seeds."""
import glob, json, os, sys
import numpy as np

logdir = sys.argv[1] if len(sys.argv) > 1 else "logs"
res = {}
for f in glob.glob(os.path.join(logdir, "tune", "*", "seed*", "train.jsonl")):
    meth_tag = f.split(os.sep)[-3]
    meth, tag = meth_tag.split("_", 1)
    rows = [json.loads(l) for l in open(f)]
    last = rows[-1]["ep"]
    pr = [r["probe_reward"] for r in rows if "probe_reward" in r and r["ep"] >= last - 300]
    pc = [r["probe_completion"] for r in rows if "probe_completion" in r and r["ep"] >= last - 300]
    res.setdefault(tag, {}).setdefault(meth, []).append((np.mean(pr), np.mean(pc)))
rank = []
for tag, d in res.items():
    r = np.mean([np.mean([x[0] for x in v]) for v in d.values()])
    c = {m: round(float(np.mean([x[1] for x in v])), 2) for m, v in d.items()}
    rank.append((r, tag, c))
for r, tag, c in sorted(rank, reverse=True):
    print(f"{tag:22s} probe_reward={r:10.0f}  completion={c}")
