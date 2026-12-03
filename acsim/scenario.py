"""Static description of the post-disaster rescue site (Section 3 of the paper).

Everything here is fixed across methods and seeds: zones, service library,
device types, phase schedule. Stochastic quantities (device positions, task
arrivals, burst timing) are drawn inside the environment from its own RNG.
Service s_j in the paper is index j-1 here.
"""
import numpy as np

L = 1000.0            # site side length (m)
H_UAV = 100.0         # UAV altitude (m)
D_MAX = 300.0         # coverage radius, 3-D distance (m)
D0 = 100.0            # rate model reference distance (m)
R_MAX = 100e6         # UAV-device peak rate (bit/s)
R_CLOUD = 20e6        # satellite backhaul (bit/s)
SAT_RTT = 0.3         # satellite round trip + remote scheduling (s)
F_UAV = 2e9           # UAV CPU (Hz)
F_CLOUD = 10e9        # remote CPU (Hz)
KAPPA = 1e-26         # effective switched capacitance
DELTA_D = 5.0         # displacement per slot (m) -> 5 m/s with 1 s slots
SLOT = 1.0            # slot duration (s)
Q_MAX = 20            # UAV CPU queue capacity
C_MAX_MB = 2048.0     # cache capacity (MB)
K = 30                # services
P_MAX = 5
DEADLINE = {1: 30.0, 2: 20.0, 3: 10.0, 4: 5.0, 5: 2.0}
UAV_COMM_RANGE = 700.0

# functional zones (Fig. 1)
ZONES = {
    "collapse": np.array([250.0, 750.0]),
    "medical": np.array([500.0, 500.0]),
    "depot": np.array([750.0, 250.0]),
}
ZONE_NAMES = ["collapse", "medical", "depot"]
REST_POINT = np.array([370.0, 630.0])   # ~170 m from the collapse zone
SPREAD = 130.0                          # std of incident points around a zone centre (m)

# ---------------------------------------------------------------- services
def s(j):
    return j - 1

# global popularity rank r_j (1 = most popular); fixed permutation
_rank_order = [26, 11, 21, 1, 5, 12, 13, 3, 19, 7, 2, 4, 6, 8, 9, 10,
               14, 15, 16, 20, 22, 23, 17, 18, 24, 25, 27, 28, 29, 30]
RANK = np.zeros(K)
for r, j in enumerate(_rank_order):
    RANK[s(j)] = r + 1

# service sizes (MB), 10-500 MB, fixed by a dedicated RNG. The library total
# (~7.5 GB) exceeds M*C_max = 6 GB for M = 3, as stated in Section 3.
_rng = np.random.RandomState(2024)
SIZE_MB = np.round(_rng.uniform(10, 500, K))
SIZE_MB[[s(26), s(13), s(11), s(21)]] = [480, 420, 350, 260]   # vision / planning models
SIZE_MB = np.clip(np.round(SIZE_MB * 7500.0 / SIZE_MB.sum()), 10, 500)

# region-service affinity sets S_r (Step 2)
REGION_SERVICES = {
    "collapse": [s(j) for j in (26, 11, 13, 21, 3, 19, 2, 8, 14, 20)],
    "medical": [s(j) for j in (1, 5, 12, 11, 21, 4, 9, 15, 22)],
    "depot": [s(j) for j in (7, 3, 19, 1, 12, 6, 10, 16, 23)],
}

# ---------------------------------------------------------------- phases
PHASES = ["ingress", "search", "rotation"]
PHASE_BOUNDS = (300, 700)                    # slot boundaries in a 1000-slot episode
PHASE_SCALE = {"ingress": 1.3, "search": 1.0, "rotation": 0.6}   # beta(tau)
# w_r: service intensity of each region in each phase (Eq. pred_demand)
PHASE_REGION_W = {
    "ingress": {"collapse": 0.6, "medical": 0.8, "depot": 1.0},
    "search": {"collapse": 1.0, "medical": 0.7, "depot": 0.3},
    "rotation": {"collapse": 0.3, "medical": 1.0, "depot": 0.6},
}
LOAD_SCALE = {"low": 0.5, "medium": 1.0, "high": 1.5}

# ---------------------------------------------------------------- devices
# name: count (for N=100), services, priority set, data MB range, Gcycles range,
#       local CPU (Hz), mobile?, home zone weights {zone: share}
DEVICE_TYPES = [
    dict(name="thermal_camera", n=20, svc=[s(11), s(13), s(26)], prio=[3, 4],
         data=(2.0, 5.0), gcyc=(1.5, 3.0), f_loc=0.3e9, mobile=True,
         zones={"collapse": 0.7, "depot": 0.3}),
    dict(name="env_sensor", n=15, svc=[s(3), s(19), s(7)], prio=[2, 3, 4],
         data=(0.1, 0.5), gcyc=(0.3, 0.8), f_loc=0.1e9, mobile=False,
         zones={"collapse": 0.5, "depot": 0.5}),
    dict(name="rescue_ugv", n=5, svc=[s(21)], prio=[5],
         data=(0.5, 2.0), gcyc=(0.6, 1.2), f_loc=0.6e9, mobile=True,
         zones={"collapse": 0.6, "medical": 0.4}),
    dict(name="responder_wearable", n=20, svc=[s(1), s(5), s(12)], prio=[1, 2],
         data=(0.1, 1.0), gcyc=(0.2, 0.6), f_loc=0.2e9, mobile=True,
         zones={"collapse": 0.5, "medical": 0.3, "depot": 0.2}),
    dict(name="triage_terminal", n=5, svc=[s(11)], prio=[3],
         data=(0.5, 2.0), gcyc=(0.8, 1.6), f_loc=0.6e9, mobile=False,
         zones={"medical": 1.0}),
    dict(name="other", n=35, svc=None, prio=[1, 2, 3, 4],
         data=(0.1, 5.0), gcyc=(0.3, 2.0), f_loc=0.3e9, mobile=True,
         zones={"collapse": 0.4, "medical": 0.35, "depot": 0.25}),
]
UGV_TYPE = 2
UGV_SERVICE = s(21)

RATE_MULT = [1.0, 0.6, 4.0, 0.8, 1.2, 0.8]   # per-type rate relative to LAMBDA_BASE
# phase-dependent activity of each device type: victim detection peaks during search,
# positioning/messaging during ingress and rotation, triage after casualties are brought out
PHASE_TYPE_ACT = {
    "ingress":  [0.3, 1.0, 0.5, 1.8, 0.3, 1.0],
    "search":   [1.5, 1.0, 1.2, 0.7, 1.0, 1.0],
    "rotation": [0.5, 1.0, 1.0, 1.5, 1.8, 1.0],
}
LAMBDA_BASE = 0.06       # tasks per device per slot at medium load, before beta(tau)
BURST_MULT = 3.0          # lambda_burst: x3 path-planning requests of UGVs in the collapse zone
BURST_LEN = 60            # slots
OFF_TYPE_AFFINITY = 0.03  # a_{n,j} for services outside a device type's own set
REGION_BOOST = 2.0        # a_{n,j} multiplier (1 + REGION_BOOST * w_r) inside S_r
ZIPF_THETA = 0.8

# ---------------------------------------------------------------- energy
# Rotary-wing propulsion power, Zeng, Xu, Zhang, IEEE TWC 18(4), 2019, Eq. (12)
# and Table I parameters.
ZENG = dict(P0=79.8563, Pi=88.6279, U_tip=120.0, v0=4.03, d0=0.6,
            rho=1.225, s=0.05, A=0.503)


def propulsion_power(V):
    z = ZENG
    blade = z["P0"] * (1 + 3 * V ** 2 / z["U_tip"] ** 2)
    induced = z["Pi"] * np.sqrt(np.sqrt(1 + V ** 4 / (4 * z["v0"] ** 4)) - V ** 2 / (2 * z["v0"] ** 2))
    parasite = 0.5 * z["d0"] * z["rho"] * z["s"] * z["A"] * V ** 3
    return blade + induced + parasite


P_HOVER = float(propulsion_power(0.0))
P_MOVE = float(propulsion_power(DELTA_D / SLOT))
E_MAX = 400e3             # battery budget per UAV per episode (J)


def phase_of(t, bounds=PHASE_BOUNDS):
    if t < bounds[0]:
        return "ingress"
    if t < bounds[1]:
        return "search"
    return "rotation"


def scaled_type_counts(N):
    base = np.array([d["n"] for d in DEVICE_TYPES], dtype=float)
    cnt = np.floor(base * N / base.sum()).astype(int)
    cnt[-1] += N - cnt.sum()
    return cnt
