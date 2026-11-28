#!/usr/bin/env python3
"""Train and evaluate one method, configuration and seed."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import json
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from acsim import scenario as S
from acsim.env import RescueEnv
from acsim.marl import ValueLearner
from acsim.pg import MAPPO, MADDPG
from acsim.heuristics import RandomPolicy, GreedyPolicy, RulePhasePolicy

torch.set_num_threads(1)

EVAL_SEEDS = list(range(10000, 10020))
BURST_SEEDS = list(range(20000, 20010))
LOADS = ["low", "medium", "high"]

# method -> (constructor, env overrides used for both training and evaluation)
METHODS = {
    "adaptcache": (lambda M, sd: ValueLearner(M, "param", "qmix", seed=sd, name="adaptcache"), {}),
    "fixed":      (lambda M, sd: ValueLearner(M, "fixed", "qmix", seed=sd, name="fixed"), {}),
    "iql":        (lambda M, sd: ValueLearner(M, "param", None, seed=sd, name="iql"), {}),
    "template":   (lambda M, sd: ValueLearner(M, "template", "qmix", seed=sd, name="template"),
                   {"template_obs": True}),
    "mappo":      (lambda M, sd: MAPPO(M, "param", seed=sd), {}),
    "maddpg":     (lambda M, sd: MADDPG(M, "param", seed=sd), {}),
    "seqdqn":     (None, {}),
    "nodiv":      (lambda M, sd: ValueLearner(M, "param", "qmix", seed=sd, name="nodiv"),
                   {"obs_no_div": True}),
    "noprio":     (lambda M, sd: ValueLearner(M, "param", "qmix", seed=sd, name="noprio"),
                   {"reward_no_prio": True}),
    "nodual":     (lambda M, sd: ValueLearner(M, "param", "qmix", seed=sd, name="nodual"),
                   {"dual_link": False}),
    "random":     (lambda M, sd: RandomPolicy(sd), {}),
    "greedy":     (lambda M, sd: GreedyPolicy(), {"offload": "nearest_shortest"}),
    "rule":       (lambda M, sd: RulePhasePolicy(), {}),
}


def parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        out[k] = v
    return out


def env_cfg(args, load, extra=None):
    c = dict(M=args.M, N=args.N, load=load, W=args.W, delta=args.delta, dw=args.dw)
    c.update(METHODS[args.method][1])
    c.update(args.sets)
    if "phase_shift" in c:                    # robustness: shift phase boundaries
        f = 1 + float(c.pop("phase_shift"))
        c["phase_bounds"] = tuple(int(b * f) for b in S.PHASE_BOUNDS)
    if extra:
        c.update(extra)
    return c


def run_episode(env, pol, seed, explore, learn, timing=None):
    o, s = env.reset(seed=seed)
    done = False
    while not done:
        t0 = time.perf_counter()
        a = pol.act(env, o, s, explore=explore)
        if timing is not None:
            timing.append(time.perf_counter() - t0)
        o2, s2, r, done = env.step(**a)
        if learn:
            pol.observe(o, s, r, o2, s2, done=done)
        o, s = o2, s2
    if learn:
        pol.end_episode()
    return env.summary()


def build_policy(args):
    ctor = METHODS[args.method][0]
    pol = ctor(args.M, args.seed)
    apply_hp(pol, args.hp)
    return pol


def apply_hp(pol, hp):
    """--hp lr=5e-4 target_every=10 ... ; applies to value-based learners only
    (QMIX family, IQL, Seq-DQN); MAPPO/MADDPG keep their own standard settings."""
    if not isinstance(pol, ValueLearner):
        return
    for k, v in (hp or {}).items():
        if k == "lr":
            for opt in [getattr(pol, n) for n in ("opt", "oa") if hasattr(pol, n)]:
                for g in opt.param_groups:
                    g["lr"] = v
        elif k in {"gamma", "batch", "train_every", "target_every", "tau", "eps", "eps_end", "eps_decay", "rs"}:
            setattr(pol, k, v)
        else:
            raise ValueError("Unsupported learner override: " + k)


def train(args, out):
    log = open(os.path.join(out, "train.jsonl"), "w")
    t_start = time.time()
    env = RescueEnv(env_cfg(args, "medium"), seed=args.seed)
    probe = RescueEnv(env_cfg(args, "medium", {"burst_prob": 0.0}), seed=args.seed)

    def episodes(pol, n, ep0, stage=None):
        for ep in range(n):
            sm = run_episode(env, pol, args.seed * 100003 + ep0 + ep, True, True)
            rec = dict(ep=ep0 + ep, reward=sm["reward"], completion=sm["completion"],
                       hp_timeout=sm["hp_timeout"], eps=getattr(pol, "eps", 0.0),
                       wall=time.time() - t_start)
            if (ep0 + ep) % args.probe_every == 0:
                ps = run_episode(probe, pol, 777, False, False)
                rec.update(probe_reward=ps["reward"], probe_completion=ps["completion"])
            if stage:
                rec["stage"] = stage
            log.write(json.dumps(rec) + "\n")
            log.flush()

    if args.method == "seqdqn":
        stage1 = ValueLearner(args.M, "move", None, seed=args.seed, name="seq_move")
        apply_hp(stage1, args.hp)
        episodes(stage1, args.episodes // 2, 0, "mobility")
        stage1.eps = 0.0
        pol = ValueLearner(args.M, "cacheonly", None, seed=args.seed + 1,
                           frozen_move=stage1, name="seqdqn")
        apply_hp(pol, args.hp)
        episodes(pol, args.episodes - args.episodes // 2, args.episodes // 2, "caching")
        torch.save({"stage1": stage1.state_dict(), "stage2": pol.state_dict()},
                   os.path.join(out, "model.pt"))
    else:
        pol = build_policy(args)
        episodes(pol, args.episodes, 0)
        torch.save(pol.state_dict(), os.path.join(out, "model.pt"))
    log.close()
    return pol, time.time() - t_start


def load_policy(args, path):
    if args.method == "seqdqn":
        d = torch.load(os.path.join(path, "model.pt"))
        stage1 = ValueLearner(args.M, "move", None, seed=args.seed)
        stage1.load_state_dict(d["stage1"])
        pol = ValueLearner(args.M, "cacheonly", None, seed=args.seed, frozen_move=stage1)
        pol.load_state_dict(d["stage2"])
        return pol
    pol = build_policy(args)
    if getattr(pol, "needs_training", False):
        pol.load_state_dict(torch.load(os.path.join(path, "model.pt")))
    return pol


def evaluate(args, pol, out, train_time):
    res = dict(method=args.method, seed=args.seed, M=args.M, N=args.N, train_time_s=train_time,
               sets=args.sets, W=args.W, delta=args.delta, dw=args.dw, loads={})
    traces = {}
    timing = []
    for load in (args.loads or LOADS):
        env = RescueEnv(env_cfg(args, load), seed=args.seed)
        eps = []
        for k, sd in enumerate(EVAL_SEEDS[:args.n_eval]):
            sm = run_episode(env, pol, sd, False, False, timing if load == "medium" else None)
            eps.append(sm)
            if load == "medium" and k < 5:
                tr = env.m
                traces[f"phase_{k}"] = np.stack([np.array(tr["alpha_trace"]), np.array(tr["beta_trace"]),
                                                 np.array(tr["gamma_trace"])], 0)
        res["loads"][load] = eps
    if not args.loads or "medium" in args.loads:
        env = RescueEnv(env_cfg(args, "medium", {"burst_time": 450}), seed=args.seed)
        bl = []
        for k, sd in enumerate(BURST_SEEDS[:max(1, args.n_eval // 2)]):
            sm = run_episode(env, pol, sd, False, False)
            bl.append(sm)
            tr = env.m
            traces[f"burst_{k}"] = np.stack([np.array(tr["alpha_trace"]), np.array(tr["beta_trace"]),
                                             np.array(tr["gamma_trace"])], 0)
        res["burst"] = bl
    res["act_ms_per_slot"] = 1e3 * float(np.mean(timing)) if timing else None
    # Single-UAV network inference time; excludes communication and cache construction.
    res["forward_ms_per_uav"] = forward_time(pol)
    with open(os.path.join(out, "eval.json"), "w") as f:
        json.dump(res, f)
    if traces:
        np.savez_compressed(os.path.join(out, "traces.npz"), **traces)


def forward_time(pol, reps=2000):
    net = getattr(pol, "q", None) or getattr(pol, "actor", None)
    if net is None:
        return None
    from acsim.marl import MultiMLP
    x = torch.zeros(1, pol.M, 45)
    if isinstance(net, MultiMLP):
        Ws = [W[0] for W in net.Ws]
        bs = [b[0] for b in net.bs]
        x1 = torch.zeros(1, 45)

        def f():
            h = x1
            for k, (W, b) in enumerate(zip(Ws, bs)):
                h = h @ W + b
                if k < len(Ws) - 1:
                    h = torch.relu(h)
            return h.argmax(-1)
    else:
        xi = torch.zeros(1, 45 + pol.M)

        def f():
            return net(xi).argmax(-1)
    with torch.no_grad():
        for _ in range(100):
            f()
        t0 = time.perf_counter()
        for _ in range(reps):
            f()
    return 1e3 * (time.perf_counter() - t0) / reps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default="main")
    p.add_argument("--method", required=True, choices=list(METHODS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--M", type=int, default=3)
    p.add_argument("--N", type=int, default=100)
    p.add_argument("--W", type=int, default=100)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--dw", type=float, default=0.1)
    p.add_argument("--n_eval", type=int, default=20)
    p.add_argument("--probe_every", type=int, default=25)
    p.add_argument("--loads", nargs="*", default=None)
    p.add_argument("--set", dest="sets", nargs="*", default=None,
                   help="env overrides, e.g. burst_mult=5 zone_offset=[100,-100] phase_shift=0.3")
    p.add_argument("--hp", nargs="*", default=None,
                   help="learner overrides, e.g. lr=5e-4 target_every=10 eps_decay=0.995")
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--model_from", default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--logdir", default="logs")
    args = p.parse_args()
    args.sets = parse_set(args.sets)
    args.hp = parse_set(args.hp)
    needs_train = args.method == "seqdqn" or getattr(build_policy(args), "needs_training", False)
    if args.eval_only and needs_train:
        if not args.model_from or not os.path.isfile(os.path.join(args.model_from, "model.pt")):
            p.error("--eval_only for a learner requires --model_from with model.pt")
    config = vars(args).copy()
    source = hashlib.sha256()
    for file in sorted(Path(__file__).parent.glob("acsim/*.py")) + [Path(__file__)]:
        source.update(file.read_bytes())
    config["source_sha256"] = source.hexdigest()
    out = os.path.join(args.logdir, args.exp, args.method + args.tag, f"seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    config_path = os.path.join(out, "args.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            previous = json.load(f)
        if previous != config:
            raise ValueError("Output directory has different configuration/source; choose a new --logdir or --tag")
    if os.path.exists(os.path.join(out, "eval.json")):
        print("exists, skip:", out)
        return
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(config, f)
    needs_train = args.method == "seqdqn" or getattr(build_policy(args), "needs_training", False)
    if args.eval_only or not needs_train:
        pol = load_policy(args, args.model_from) if (needs_train and args.model_from) else build_policy(args)
        tt = None
        if needs_train and args.model_from:
            ev = os.path.join(args.model_from, "eval.json")
            if os.path.exists(ev):
                tt = json.load(open(ev)).get("train_time_s")
    else:
        pol, tt = train(args, out)
    evaluate(args, pol, out, tt)
    print("done:", out)


if __name__ == "__main__":
    main()
