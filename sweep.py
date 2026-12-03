#!/usr/bin/env python3
"""Run a whole experiment group in parallel (one process per job, CPU only).

  python sweep.py --exp main     --workers 14 --seeds 20 --episodes 3000
  python sweep.py --exp ablation --workers 14 --seeds 20 --episodes 3000
  python sweep.py --exp robust   --workers 14 --seeds 20          # eval only, needs main
  python sweep.py --exp scale    --workers 14 --seeds 10 --episodes 3000
  python sweep.py --exp sens     --workers 14 --seeds 10 --episodes 3000
  python sweep.py --exp main --dry   # list jobs only

Finished jobs (eval.json present) are skipped, so a sweep can be resumed.
"""
import argparse
import multiprocessing as mp
import os
import subprocess
import sys
import time

LEARNERS = ["adaptcache", "fixed", "iql", "template", "seqdqn", "maddpg", "mappo"]
HEURISTICS = ["random", "greedy", "rule"]
ROBUST = {
    "phase_early": ["phase_shift=-0.3"],
    "phase_late": ["phase_shift=0.3"],
    "burst2": ["burst_mult=2", "burst_prob=1.0"],
    "burst5": ["burst_mult=5", "burst_prob=1.0"],
    "zone_shift": ["zone_offset=[100,-100]"],
}
ROBUST_METHODS = ["adaptcache", "template", "fixed", "mappo", "rule"]
SCALE = [(5, 167), (7, 233)]
SCALE_METHODS = ["adaptcache", "iql", "template", "mappo", "rule"]
TUNE = {
    "paper": [],                                            # Table 4 as written
    "lr5e-4_t10": ["lr=5e-4", "target_every=10"],           # soft update after every gradient step
    "lr1e-4_t10": ["lr=1e-4", "target_every=10"],
    "lr5e-4_t10_slow": ["lr=5e-4", "target_every=10", "eps_decay=0.998"],
}
SENS_DELTA = [0.01, 0.03, 0.05, 0.10, 0.20]
SENS_W = [50, 100, 150, 200]
SENS_DW = [0.02, 0.05, 0.10, 0.20, 0.30]


def jobs_for(a):
    J = []
    base = [sys.executable, "run.py", "--logdir", a.logdir, "--episodes", str(a.episodes),
            "--n_eval", str(a.n_eval)] + (["--hp"] + a.hp if a.hp else [])
    seeds = range(a.seed0, a.seed0 + a.seeds)
    if a.exp == "main":
        for sd in seeds:
            for m in LEARNERS + HEURISTICS:
                J.append(base + ["--exp", "main", "--method", m, "--seed", str(sd)])
    elif a.exp == "ablation":
        for sd in seeds:
            for m in ["nodiv", "noprio", "nodual"]:
                J.append(base + ["--exp", "ablation", "--method", m, "--seed", str(sd)])
    elif a.exp == "robust":
        for sd in seeds:
            for tag, sets in ROBUST.items():
                for m in ROBUST_METHODS:
                    src = os.path.join(a.logdir, "main", m, f"seed{sd}")
                    J.append(base + ["--exp", f"robust_{tag}", "--method", m, "--seed", str(sd),
                                     "--eval_only", "--model_from", src, "--loads", "medium",
                                     "--set"] + sets)
    elif a.exp == "scale":
        for sd in seeds:
            for M, N in SCALE:
                for m in SCALE_METHODS:
                    J.append(base + ["--exp", f"scale_M{M}", "--method", m, "--seed", str(sd),
                                     "--M", str(M), "--N", str(N), "--loads", "medium"])
    elif a.exp == "sens":
        for sd in seeds:
            for d in SENS_DELTA:
                for W in SENS_W:
                    if (d, W) == (0.05, 100):
                        continue          # default setting comes from main
                    J.append(base + ["--exp", "sens", "--method", "adaptcache", "--seed", str(sd),
                                     "--delta", str(d), "--W", str(W), "--loads", "medium",
                                     "--tag", f"_d{d}_W{W}"])
            for dw in SENS_DW:
                if dw == 0.10:
                    continue
                J.append(base + ["--exp", "sens", "--method", "adaptcache", "--seed", str(sd),
                                 "--dw", str(dw), "--loads", "medium", "--tag", f"_dw{dw}"])
    elif a.exp == "tune":
        # same hyper-parameters must then be used for every value-based learner
        for sd in seeds:
            for tag, hp in TUNE.items():
                for m in ["adaptcache", "template"]:
                    J.append(base + ["--exp", "tune", "--method", m, "--seed", str(sd), "--loads", "medium",
                                     "--tag", "_" + tag] + (["--hp"] + hp if hp else []))
    else:
        raise SystemExit("unknown exp " + a.exp)
    return J


def work(cmd):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    t0 = time.time()
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = p.stdout.strip().splitlines()[-1:] if p.stdout else [""]
    return p.returncode, time.time() - t0, " ".join(cmd[cmd.index("--exp"):]), tail[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--n_eval", type=int, default=20, help="evaluation episodes per load")
    ap.add_argument("--hp", nargs="*", default=None, help="learner overrides passed to run.py")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    J = jobs_for(a)
    print(f"{len(J)} jobs, {a.workers} workers")
    if a.dry:
        for j in J[:20]:
            print(" ".join(j))
        return
    ctx = mp.get_context("spawn")
    done = 0
    with ctx.Pool(a.workers) as pool:
        for rc, dt, name, tail in pool.imap_unordered(work, J):
            done += 1
            flag = "OK " if rc == 0 else "ERR"
            print(f"[{done}/{len(J)}] {flag} {dt/60:6.1f} min  {name}  {tail}", flush=True)


if __name__ == "__main__":
    main()
