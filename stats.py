#!/usr/bin/env python3
"""Aggregate eval.json logs -> summary.json, CSV and LaTeX tables with
95% CIs and significance tests against ADAPTCACHE.

Per-seed value = mean over that seed's evaluation episodes; statistics are
taken across seeds (independent training runs). Tests: paired t-test and
Mann-Whitney U (two-sided), each Holm-corrected over baselines.

  python stats.py --logdir logs --out results
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy import stats as st

METRICS = ["completion", "latency", "hp_timeout", "lp_timeout", "energy_kj", "e_fly_kj", "e_comp_kj",
           "hit_rate", "coverage", "overlap", "load_std", "jaccard", "reward", "local_share",
           "backhaul_mb", "prefetch_mb", "n_updates", "hp_fail_share", "lp_fail_share",
           "dual_n", "dual_timeout", "single_hp_n", "single_hp_timeout", "tasks"]
LOWER_BETTER = {"latency", "hp_timeout", "lp_timeout", "energy_kj", "load_std", "jaccard"}
NAMES = {"adaptcache": "ADAPTCACHE", "fixed": "Fixed-Weight", "iql": "IQL", "template": "Template-RL",
         "seqdqn": "Sequential-DQN", "maddpg": "MADDPG", "mappo": "MAPPO", "random": "Random",
         "greedy": "Greedy", "rule": "Rule-Phase", "nodiv": "w/o Diversity", "noprio": "w/o Priority",
         "nodual": "w/o Dual-link"}


def load_group(logdir, exp):
    """-> {method_tag: {seed: eval_dict}}"""
    out = {}
    for f in glob.glob(os.path.join(logdir, exp, "*", "seed*", "eval.json")):
        parts = f.split(os.sep)
        meth, seed = parts[-3], int(parts[-2][4:])
        out.setdefault(meth, {})[seed] = json.load(open(f))
    return out


def per_seed(group, load, key="loads"):
    """-> {method: {seed: {metric: value}}}"""
    res = {}
    for meth, seeds in group.items():
        for sd, ev in seeds.items():
            eps = ev[key][load] if key == "loads" else ev[key]
            if not eps:
                continue
            res.setdefault(meth, {})[sd] = {m: float(np.mean([e[m] for e in eps])) for m in METRICS}
            res[meth][sd]["train_time_s"] = ev.get("train_time_s")
            res[meth][sd]["forward_ms_per_uav"] = ev.get("forward_ms_per_uav")
    return res


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan")
    return float(x.mean()), float(st.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def holm(pvals):
    keys = sorted(pvals, key=lambda k: pvals[k])
    m = len(keys)
    adj, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    return adj


def compare(ps, ref="adaptcache", metrics=METRICS):
    """mean/CI per method + tests vs ref on seeds present in both."""
    summ = {}
    for meth, seeds in ps.items():
        summ[meth] = {"n": len(seeds)}
        for m in metrics + ["train_time_s", "forward_ms_per_uav"]:
            vals = [v[m] for v in seeds.values() if v.get(m) is not None]
            if vals:
                mu, h = ci95(vals)
                summ[meth][m] = {"mean": mu, "ci": h}
    if ref not in ps:
        return summ
    for m in metrics:
        pt, pu = {}, {}
        for meth in ps:
            if meth == ref:
                continue
            common = sorted(set(ps[ref]) & set(ps[meth]))
            a = np.array([ps[ref][s][m] for s in common])
            b = np.array([ps[meth][s][m] for s in common])
            if len(common) >= 2 and np.any(a != b):
                pt[meth] = float(st.ttest_rel(a, b).pvalue)
                pu[meth] = float(st.mannwhitneyu(a, b, alternative="two-sided").pvalue)
        for meth, p in holm(pt).items():
            summ[meth][m]["p_t_holm"] = p
        for meth, p in holm(pu).items():
            summ[meth][m]["p_u_holm"] = p
    return summ


def fmt(d, m, digits=1, pct=False):
    if m not in d:
        return "--"
    s = f"{d[m]['mean']:.{digits}f}"
    if not np.isnan(d[m]["ci"]):
        s += f"$\\pm${d[m]['ci']:.{digits}f}"
    p1, p2 = d[m].get("p_t_holm"), d[m].get("p_u_holm")
    if p1 is not None and p2 is not None and max(p1, p2) < 0.05:
        s += "$^{*}$"
    return s


def latex_table(summ, order, cols, caption, label):
    head = " & ".join(["Method"] + [c[1] for c in cols])
    lines = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\footnotesize", "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             head + " \\\\", "\\midrule"]
    for meth in order:
        if meth not in summ:
            continue
        row = [NAMES.get(meth.split("_")[0], meth)] + [fmt(summ[meth], c[0], c[2]) for c in cols]
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    allsum = {}
    cols = [("completion", "Compl. (\\%)", 1), ("latency", "Latency (s)", 2),
            ("hp_timeout", "H-P TO (\\%)", 1), ("energy_kj", "Energy (kJ)", 0),
            ("hit_rate", "Hit (\\%)", 1), ("coverage", "Cov. (\\%)", 1), ("load_std", "Load std", 2)]
    tex = []

    main_g = load_group(a.logdir, "main")
    abl_g = load_group(a.logdir, "ablation")
    if main_g:
        allsum["main"] = {}
        order = ["random", "greedy", "rule", "seqdqn", "fixed", "template", "iql", "maddpg", "mappo",
                 "adaptcache"]
        for load in ["low", "medium", "high"]:
            ps = per_seed(main_g, load)
            allsum["main"][load] = compare(ps)
            tex.append(latex_table(allsum["main"][load], order, cols,
                                   f"Overall comparison ({load} load), mean $\\pm$ 95\\% CI over seeds",
                                   f"tab:main_{load}"))
        ps = per_seed(main_g, None, key="burst")
        allsum["main"]["burst"] = compare(ps)
    if abl_g or main_g:
        merged = {k: v for k, v in main_g.items() if k in ("adaptcache", "fixed", "iql")}
        merged.update(abl_g)
        allsum["ablation"] = {}
        for load in ["low", "medium", "high"]:
            allsum["ablation"][load] = compare(per_seed(merged, load))
        tex.append(latex_table(allsum["ablation"]["medium"],
                               ["adaptcache", "fixed", "nodiv", "noprio", "iql", "nodual"], cols,
                               "Ablation (medium load). w/o Adaptive = Fixed-Weight, w/o Coord = IQL",
                               "tab:ablation"))
    # robustness
    rob = {}
    for d in sorted(glob.glob(os.path.join(a.logdir, "robust_*"))):
        tag = os.path.basename(d)
        rob[tag] = compare(per_seed(load_group(a.logdir, tag), "medium"))
    if rob:
        allsum["robust"] = rob
        rcols = [("completion", "Compl. (\\%)", 1), ("hp_timeout", "H-P TO (\\%)", 1),
                 ("hit_rate", "Hit (\\%)", 1)]
        for tag, sm in rob.items():
            tex.append(latex_table(sm, ["rule", "fixed", "template", "mappo", "adaptcache"], rcols,
                                   f"Robustness: {tag[7:]} (trained on nominal scenario)", f"tab:{tag}"))
    # scalability
    sc = {}
    for d in sorted(glob.glob(os.path.join(a.logdir, "scale_M*"))):
        tag = os.path.basename(d)
        sc[tag] = compare(per_seed(load_group(a.logdir, tag), "medium"))
    if main_g:
        sc["scale_M3"] = {k: v for k, v in allsum["main"]["medium"].items()
                          if k in ("adaptcache", "iql", "template", "mappo", "rule")}
    if len(sc) > 1:
        allsum["scale"] = sc
        scols = [("completion", "Compl. (\\%)", 1), ("hp_timeout", "H-P TO (\\%)", 1),
                 ("train_time_s", "Train (s)", 0), ("forward_ms_per_uav", "Fwd (ms)", 3)]
        for tag in sorted(sc):
            tex.append(latex_table(sc[tag], ["rule", "template", "iql", "mappo", "adaptcache"], scols,
                                   f"Scalability: {tag[6:]}", f"tab:{tag}"))
    # sensitivity
    sens_g = load_group(a.logdir, "sens")
    if sens_g:
        if "adaptcache" in main_g:
            sens_g["adaptcache_default"] = main_g["adaptcache"]
        ps = per_seed(sens_g, "medium")
        allsum["sens"] = compare(ps, ref="adaptcache_default")
    json.dump(allsum, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    open(os.path.join(a.out, "tables.tex"), "w").write("\n\n".join(tex))
    # flat csv for quick inspection
    with open(os.path.join(a.out, "summary.csv"), "w") as f:
        f.write("group,setting,method,metric,mean,ci,p_t_holm,p_u_holm,n\n")

        def dump(group, setting, sm):
            for meth, d in sm.items():
                for m, v in d.items():
                    if isinstance(v, dict):
                        f.write(f"{group},{setting},{meth},{m},{v['mean']},{v['ci']},"
                                f"{v.get('p_t_holm', '')},{v.get('p_u_holm', '')},{d['n']}\n")
        for g, sub in allsum.items():
            if g == "sens":
                dump(g, "medium", sub)
            else:
                for setting, sm in sub.items():
                    dump(g, setting, sm)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
