# AdaptCache

Code accompanying **AdaptCache: Multi-Agent Learning of Parameterized Service Caching for UAV Edge Computing in Post-Disaster Response**.

## Versions

The `main` branch contains the authors' original experimental implementation. The fixed tag [`paper-jsa-submission`](https://github.com/sdt-mcs/AdaptCache/tree/paper-jsa-submission) identifies this source release. Subsequent implementation changes are kept on [`development`](https://github.com/sdt-mcs/AdaptCache/tree/development).

## Installation

Python 3.10 or later is recommended. The simulator and learners run on CPU.

```bash
python -m pip install -r requirements.txt
```

## Running experiments

Train and evaluate one run with the default parameters:

```bash
python run.py --method adaptcache --seed 0 --episodes 3000
```

Run the main comparison and ablations:

```bash
python sweep.py --exp main --seeds 20 --workers 1 --episodes 3000
python sweep.py --exp ablation --seeds 20 --workers 1 --episodes 3000
```

Adjust `--workers` to the available CPU and memory. `--hp` overrides learner parameters, for example `--hp lr=1e-4 target_every=200`. Each run writes its arguments to `args.json`, its training history to `train.jsonl`, and evaluation results to `eval.json`. Learned policies are saved as `model.pt`. Use separate log directories for different configurations. The archive contains source code; trained checkpoints and experiment logs are not bundled.

Robustness evaluation loads the models from the main experiment. Fleet-size and sensitivity experiments train their own policies:

```bash
python sweep.py --exp robust --seeds 20 --workers 1
python sweep.py --exp scale --seeds 5 --workers 1 --episodes 3000
python sweep.py --exp sens --seeds 5 --workers 1 --episodes 3000
```

Use `python run.py --help` and `python sweep.py --help` for all options. The commands above use source defaults; any experiment-specific overrides must be supplied explicitly.

## Tables and figures

```bash
python stats.py --logdir logs --out results
cd plots
python fig_overall.py
python fig_energy_convergence.py
python fig_adapt.py
python fig_ablation.py
python fig_sensitivity.py
python fig_scale.py
```

| Script | Output |
| --- | --- |
| `stats.py` | `results/summary.json`, `summary.csv`, `tables.tex` |
| `fig_overall.py` | `overall_final.pdf` |
| `fig_energy_convergence.py` | `fig2_auxiliary_v5_Final.pdf` |
| `fig_adapt.py` | `fig3_dynamic_scalability.pdf` |
| `fig_ablation.py` | `fig4_ablation_extended.pdf` |
| `fig_sensitivity.py` | `fig5_sensitivity_v2.pdf` |
| `fig_scale.py` | `fig_scale.pdf` |

Figures are written to `figs/`. Complete the corresponding experiment groups before aggregating or plotting their outputs.

## Source layout

- `acsim/scenario.py`: service catalog, device types, workload and physical parameters.
- `acsim/env.py`: mobility, task processing, caching, offloading and metric collection.
- `acsim/marl.py`: QMIX, IQL and sequential value-based policies.
- `acsim/pg.py`: MAPPO and MADDPG baselines.
- `acsim/heuristics.py`: non-learning controllers.
- `run.py`, `sweep.py`: individual runs and experiment groups.
- `stats.py`, `plots/`: aggregation and visualization.

This release preserves the original simulator assumptions, including directional movement and service prefetching that does not consume task-forwarding capacity. The development branch uses different model and accounting choices and should be evaluated separately.
