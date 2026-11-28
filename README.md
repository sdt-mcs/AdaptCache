# AdaptCache

This revision changes the simulator and training semantics. It is not a verified reproduction of the numerical tables in the submitted manuscript. Original experiment outputs must not be mixed with this revision.

## Environment and quick checks

Python >=3.10, CPU. Install with `python -m pip install -r requirements.txt`.
Run `python -m unittest discover -s tests -v` before experiments.

```
python run.py --method adaptcache --episodes 2 --n_eval 1 --logdir logs_smoke
python run.py --method seqdqn --episodes 2 --n_eval 1 --logdir logs_smoke
python run.py --method seqdqn --eval_only --model_from logs_smoke/main/seqdqn/seed0 --tag _reload --n_eval 1 --logdir logs_smoke
python sweep.py --exp main --seeds 20 --workers 1 --episodes 3000 --logdir logs_corrected
python stats.py --logdir logs_corrected --out results
```

Choose worker count to fit the machine. The full main experiment is expensive; smoke runs do not validate manuscript rankings. Use a new output directory when changing configuration or source; incompatible existing output directories raise an error. Evaluation of learners requires a checkpoint.

## Simulation model

- Default movement: nine destinations `{250,500,750}²`, at most 5 m per slot, reselected every slot. Controllers use the same destination set.
- Default provisioning: one FIFO reservation timeline per UAV shared by forwarded tasks and service downloads. Existing cache stays active during provisioning; an entire requested configuration activates at a subsequent slot boundary after all its new services finish downloading. New requests are ignored while a reconfiguration is pending. Cache content is initially preinstalled without transfer cost. Prefetch traffic is scheduled bytes, not necessarily bytes delivered before the horizon. Update cost counts accepted configuration changes.
- Legacy modes are explicit: `--set movement=direction prefetch=ideal enforce_energy=false`. These retain old modeling assumptions but do not undo bug fixes; they do not reproduce old results automatically.
- If propulsion for a slot is unaffordable, the UAV becomes inactive permanently, without a return-flight model. An unaffordable CPU job is rejected. Energy for started computation is reserved in full.
- Future completions enter an event heap and settle in chronological order after all UAV CPUs advance for the slot. Duplicate cancellation uses outcomes known before a slot's CPU simulation; intra-slot cancellation is not modeled.
- The episode is finite. Generation stops at T, processing drains, and the terminal transition includes drain task rewards and computation energy. No additional propulsion is charged during drain (an explicit post-horizon accounting assumption). Deadline-capped latency is averaged over unique resolved tasks; late and dropped tasks contribute their deadlines. Training targets stop bootstrap at episode termination.
- Construction seed determines device-type region assignment; evaluation reset seed controls subsequent episode randomness. Thus different training seeds also carry different layouts.

## Reporting and limitations

Summaries use seed-level episode means, paired t and paired Wilcoxon tests with separate Holm correction across baselines for each metric/load. The output field is `p_w_holm`, replacing `p_u_holm`. Shared seed indices alone do not establish valid experimental pairing; preserve and document scene generation. The tests are not a substitute for trace-matched evaluation or a statistical design review.

See `FIX_CHECKLIST.md` for changes and validation status. No license has been selected. Checkpoints and original evaluation logs are not included. Full training and manuscript-number reproduction remain pending.
