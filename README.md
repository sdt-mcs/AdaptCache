# AdaptCache

Simulation code for **AdaptCache: Multi-Agent Learning of Parameterized Service Caching for UAV Edge Computing in Post-Disaster Response**.

The repository includes the UAV edge-computing simulator, caching and offloading policies, multi-agent learning baselines, and scripts for evaluation and plotting.

Install the dependencies and run a simulation experiment:

```bash
python -m pip install -r requirements.txt
python run.py --method adaptcache --seed 0 --episodes 3000
```

Simulation runtime depends on the CPU, parallelism, and software environment. Run configurations are saved with the experiment outputs.
