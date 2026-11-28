"""Slot-based UAV edge-computing simulator."""
import math
import heapq
import numpy as np
from . import scenario as S

MOVE_VEC = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1],
                     [1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=float)
MOVE_VEC[5:] /= math.sqrt(2.0)
N_MOVE = 9
N_PARAM = 7
OBS_DIM = 45
STATE_DIM = 8

DEFAULT_CFG = dict(
    M=3, N=100, load="medium", T=1000,
    W=100, delta=0.05, dw=0.1, pred_horizon=30,
    dual_link=True, obs_no_div=False, reward_no_prio=False,
    phase_bounds=S.PHASE_BOUNDS, burst_prob=0.5, burst_time=None,
    burst_mult=S.BURST_MULT, zone_offset=(0.0, 0.0),
    offload="latency", drain=30.0,
    movement="hover", prefetch="shared", enforce_energy=True,
)


class Group:
    """One task; holds 1 copy (single link) or 2 copies (dual link)."""
    __slots__ = ("gen", "dl", "prio", "svc", "bits", "cyc", "n_copies", "n_out",
                 "best", "credited", "primary", "dual", "path")

    def __init__(self, gen, dl, prio, svc, bits, cyc):
        self.gen, self.dl, self.prio, self.svc = gen, dl, prio, svc
        self.bits, self.cyc = bits, cyc
        self.n_copies, self.n_out, self.best = 1, 0, math.inf
        self.credited, self.primary, self.dual = False, -1, False
        self.path = "local"


class Copy:
    __slots__ = ("g", "arr", "seq")

    def __init__(self, g, arr, seq):
        self.g, self.arr, self.seq = g, arr, seq


class RescueEnv:
    def __init__(self, cfg=None, seed=0):
        c = dict(DEFAULT_CFG)
        if cfg:
            unknown = set(cfg) - set(DEFAULT_CFG) - {"template_obs"}
            if unknown:
                raise ValueError("Unknown environment settings: " + repr(sorted(unknown)))
            c.update(cfg)
        if min(c["T"], c["W"], c["M"], c["N"]) <= 0:
            raise ValueError("T, W, M and N must be positive")
        if c["drain"] < max(S.DEADLINE.values()):
            raise ValueError("drain must cover the longest task deadline")
        self.cfg = c
        self.M, self.N, self.T = c["M"], c["N"], c["T"]
        self.rng = np.random.RandomState(seed)
        self.load_scale = S.LOAD_SCALE[c["load"]]
        self.Wmax = max(200, c["W"]) + 1
        off = np.array(c["zone_offset"], dtype=float)
        self.true_centers = np.stack([S.ZONES[z] + off for z in S.ZONE_NAMES])
        self.nom_centers = np.stack([S.ZONES[z] for z in S.ZONE_NAMES])
        self.rest_point = S.REST_POINT + off
        self._build_devices()
        self._build_request_tables()
        self.templates = build_templates()
        self.wr_table = {p: np.array([S.PHASE_REGION_W[p][z] for z in S.ZONE_NAMES])
                         for p in S.PHASES}
        self.region_mask = np.zeros((3, S.K))
        for r, z in enumerate(S.ZONE_NAMES):
            self.region_mask[r, S.REGION_SERVICES[z]] = 1.0
        self.size = S.SIZE_MB
        self.reset()

    # setup
    def _build_devices(self):
        cnt = S.scaled_type_counts(self.N)
        types, zones = [], []
        for ti, d in enumerate(S.DEVICE_TYPES):
            names = list(d["zones"].keys())
            share = np.array([d["zones"][z] for z in names])
            for _ in range(cnt[ti]):
                types.append(ti)
                zones.append(S.ZONE_NAMES.index(names[self.rng.choice(len(names), p=share)]))
        self.dtype = np.array(types)
        self.work_zone = np.array(zones)
        self.mobile = np.array([S.DEVICE_TYPES[t]["mobile"] for t in self.dtype])
        self.f_loc = np.array([S.DEVICE_TYPES[t]["f_loc"] for t in self.dtype])
        self.rate_mult = np.array([S.RATE_MULT[t] for t in self.dtype])
        self.is_ugv = self.dtype == S.UGV_TYPE

    def _build_request_tables(self):
        """cdf[type, region, phase, K] for p_{n,j} ∝ r_j^-theta * a_{n,j}(t)."""
        nt = len(S.DEVICE_TYPES)
        self.cdf = np.zeros((nt, 3, 3, S.K))
        zipf = S.RANK ** (-S.ZIPF_THETA)
        for ti, d in enumerate(S.DEVICE_TYPES):
            base = np.ones(S.K) if d["svc"] is None else np.full(S.K, S.OFF_TYPE_AFFINITY)
            if d["svc"] is not None:
                base[d["svc"]] = 1.0
            for r, z in enumerate(S.ZONE_NAMES):
                for pi, p in enumerate(S.PHASES):
                    a = base.copy()
                    a[S.REGION_SERVICES[z]] *= 1 + S.REGION_BOOST * S.PHASE_REGION_W[p][z]
                    pr = zipf * a
                    self.cdf[ti, r, pi] = np.cumsum(pr / pr.sum())
        self.prio_choices = [np.array(d["prio"]) for d in S.DEVICE_TYPES]

    # reset
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        c, M, N = self.cfg, self.M, self.N
        self.t = 0
        # devices start at the staging area (depot) except static ones
        off = self.rng.normal(0, 70, (N, 2))
        self.offset = self.rng.normal(0, S.SPREAD, (N, 2))
        home = self.true_centers[self.work_zone] + self.offset
        stage = self.true_centers[2] + off
        self.pos = np.where(self.mobile[:, None], stage, home)
        self.pos = np.clip(self.pos, 0, S.L)
        self.vel = np.zeros((N, 2))
        # UAVs on a circle around the site centre
        ang = 2 * np.pi * np.arange(M) / M + np.pi / 4
        self.upos = np.stack([500 + 250 * np.cos(ang), 500 + 250 * np.sin(ang)], 1)
        self.energy_left = np.full(M, S.E_MAX)
        self.params = np.full((M, 3), 1.0 / 3)
        self.tmpl_id = np.full(M, -1)
        init = knapsack(S.RANK ** -1.0, self.size)
        self.cache = np.tile(init, (M, 1))
        self.queues = [[] for _ in range(M)]
        self.cpu_free = np.zeros(M)
        self.bh_free = np.zeros(M)
        self.local_free = np.zeros(N)
        self.seq = 0
        self.events = []
        self.event_seq = 0
        self.pending_cache = [None] * M
        self.active = np.ones(M, dtype=bool)
        # predictor history (ring buffers)
        W = self.Wmax
        self.h_req = np.zeros((W, M, S.K), dtype=np.float32)
        self.h_psum = np.zeros((W, M, S.K), dtype=np.float32)
        self.h_cnt = np.zeros((W, M, S.K), dtype=np.float32)
        self.global_counts = np.zeros(S.K)
        # burst
        if c["burst_time"] is not None:
            self.burst_t = int(c["burst_time"])
        elif self.rng.rand() < c["burst_prob"]:
            self.burst_t = int(self.rng.randint(350, 600))
        else:
            self.burst_t = -10 ** 9
        # recent stats per UAV
        self.recent_hp = np.zeros((5, M))
        self.recent_n = np.zeros((5, M))
        self.recent_lat = np.zeros((5, M))
        self.recent_latn = np.zeros((5, M))
        self.m = new_metrics(M)
        self._slot_acc()
        self.cov = self._coverage()
        return self.obs(), self.state()

    def _slot_acc(self):
        self.r_task = 0.0
        self.hits = 0
        self.misses = 0
        self.e_slot = 0.0

    # helpers
    def phase(self, t=None):
        return S.phase_of(self.t if t is None else t, self.cfg["phase_bounds"])

    def _coverage(self):
        d2 = ((self.pos[:, None, :] - self.upos[None, :, :]) ** 2).sum(-1) + S.H_UAV ** 2
        self.dist = np.sqrt(d2)
        return (self.dist <= S.D_MAX) & self.active[None, :]

    def device_region(self, pos=None, centers=None):
        pos = self.pos if pos is None else pos
        centers = self.true_centers if centers is None else centers
        return np.argmin(((pos[:, None, :] - centers[None]) ** 2).sum(-1), 1)

    def in_burst(self):
        return 0 <= self.t - self.burst_t < S.BURST_LEN

    # step
    def step(self, move, flag=None, param=None, template=None, cache_override=None):
        """move/flag/param/template: int arrays of length M.
        template[m] = -1 keeps the cache; k >= 0 installs template k.
        cache_override: dict m -> bool[K] (heuristics)."""
        M, t = self.M, self.t
        flag = np.zeros(M, int) if flag is None else np.asarray(flag)
        param = np.zeros(M, int) if param is None else np.asarray(param)
        self._slot_acc()
        self._activate_prefetch(t)
        i5 = t % 5
        self.recent_hp[i5] = 0
        self.recent_n[i5] = 0
        self.recent_lat[i5] = 0
        self.recent_latn[i5] = 0
        self.h_req[t % self.Wmax] = 0
        self.h_psum[t % self.Wmax] = 0
        self.h_cnt[t % self.Wmax] = 0
        # 1. parameter adjustment (Eq. param_renorm)
        dw = self.cfg["dw"]
        for m in range(M):
            p = int(param[m])
            if p > 0:
                k, sign = (p - 1) // 2, (1 if p % 2 == 1 else -1)
                self.params[m, k] = max(0.0, self.params[m, k] + sign * dw)
                self.params[m] /= self.params[m].sum()
        # 2. UAV movement + flight energy
        mv = np.asarray(move)
        if self.cfg["movement"] == "hover":
            points = np.array([(x, y) for x in (250., 500., 750.) for y in (250., 500., 750.)])
            diff = points[mv] - self.upos
            norm = np.linalg.norm(diff, axis=1)
            displacement = diff * np.minimum(1., S.DELTA_D / np.maximum(norm, 1e-12))[:, None]
        elif self.cfg["movement"] == "direction":
            displacement = MOVE_VEC[mv] * S.DELTA_D
        else:
            raise ValueError("movement must be hover or direction")
        proposed = np.clip(self.upos + displacement, 0, S.L)
        speeds = np.linalg.norm(proposed - self.upos, axis=1) / S.SLOT
        e_fly = S.propulsion_power(speeds) * S.SLOT
        if self.cfg["enforce_energy"]:
            self.active &= self.energy_left >= e_fly
        proposed[~self.active] = self.upos[~self.active]
        e_fly = np.where(self.active, e_fly, 0.)
        self.upos = proposed
        self.energy_left -= e_fly
        self.e_slot += e_fly.sum()
        self.m["e_fly"] += e_fly.sum()
        # 3. device mobility
        self._move_devices()
        self.cov = self._coverage()
        # 4. task generation + offloading (uses cache C(t))
        self._generate_and_offload()
        # 5. CPU processing for [t, t+1)
        for m in range(M):
            self._run_cpu(m, t + S.SLOT)
        self._purge_expired(t + S.SLOT)
        self._flush_events(t + S.SLOT)
        # 6. Request cache reconfiguration.
        n_upd = 0
        new_cache = self.cache.copy()
        for m in range(M):
            if cache_override is not None and m in cache_override:
                new_cache[m] = cache_override[m]
                n_upd += 1
            elif template is not None and template[m] >= 0:
                new_cache[m] = self.templates[template[m]]
                n_upd += 1
            elif flag[m] == 1:
                new_cache[m] = self.predict_cache(m)
                n_upd += 1
        dl_mb = ((new_cache & ~self.cache) * self.size).sum()
        self.m["prefetch_mb"] += dl_mb
        self.m["n_updates"] += n_upd
        if self.cfg["prefetch"] == "ideal":
            self.cache = new_cache
            if template is not None:
                for m in range(M):
                    if template[m] >= 0:
                        self.tmpl_id[m] = template[m]
        elif self.cfg["prefetch"] == "shared":
            accepted = 0
            dl_mb = 0.
            for m in range(M):
                if not self.active[m] or self.pending_cache[m] is not None:
                    continue
                if np.array_equal(new_cache[m], self.cache[m]):
                    continue
                mb = float(((new_cache[m] & ~self.cache[m]) * self.size).sum())
                start = max(t + S.SLOT, self.bh_free[m])
                finish = start + mb * 8e6 / S.R_CLOUD
                self.bh_free[m] = finish
                self.pending_cache[m] = (finish, new_cache[m].copy(), int(template[m]) if template is not None else -1)
                dl_mb += mb
                accepted += 1
            self.m["prefetch_mb"] -= ((new_cache & ~self.cache) * self.size).sum()
            self.m["prefetch_mb"] += dl_mb
            self.m["n_updates"] += accepted - n_upd
            n_upd = accepted
        else:
            raise ValueError("prefetch must be shared or ideal")
        # Drain completes the finite episode; include its rewards and computation cost.
        done = t + 1 >= self.T
        if done:
            self._drain()
        # 7. reward
        covered = self.cov.any(1)
        n_cov = covered.sum()
        r_cov = 5.0 * n_cov / self.N
        r_cache = 2.0 * (self.hits - self.misses) - 3.0 * n_upd
        reward = self.r_task + r_cov + r_cache - 0.01 * self.e_slot
        # 8. per-slot metrics
        mm = self.m
        mm["slots"] += 1
        mm["coverage"] += n_cov / self.N
        multi = (self.cov.sum(1) >= 2).sum()
        mm["overlap"] += multi / max(n_cov, 1)
        ql = np.array([len(q) for q in self.queues])
        mm["load_std"] += ql.std()
        mm["jaccard"] += mean_jaccard(self.cache)
        mm["reward"] += reward
        mm["alpha_trace"].append(self.params[:, 0].copy())
        mm["beta_trace"].append(self.params[:, 1].copy())
        mm["gamma_trace"].append(self.params[:, 2].copy())
        self.t += 1
        done = self.t >= self.T
        return self.obs(), self.state(), reward, done

    # mobility
    def _move_devices(self):
        N, rng, ph = self.N, self.rng, self.phase()
        if ph == "search" and self.t % 100 == 0:          # incident points shift
            resel = rng.rand(N) < 0.3
            self.offset[resel] = rng.normal(0, S.SPREAD, (resel.sum(), 2))
        tgt = self.true_centers[self.work_zone] + self.offset
        if ph == "rotation":
            back = self.work_zone == 0
            tgt[back] = self.rest_point + 0.4 * self.offset[back]
        d = tgt - self.pos
        dn = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        speed = rng.uniform(0, 2, (N, 1))
        ang = rng.uniform(0, 2 * np.pi, N)
        rnd = np.stack([np.cos(ang), np.sin(ang)], 1)
        toward = rng.rand(N, 1) < 0.7
        step = np.where(toward, d / dn * np.minimum(speed, dn), rnd * speed)
        step[~self.mobile] = 0.0
        self.vel = step / S.SLOT
        self.pos = np.clip(self.pos + step, 0, S.L)

    # tasks
    def _rates(self):
        ph = self.phase()
        act = np.asarray(S.PHASE_TYPE_ACT[ph])[self.dtype]
        lam = S.LAMBDA_BASE * self.load_scale * S.PHASE_SCALE[ph] * self.rate_mult * act
        if self.in_burst():
            reg = self.device_region()
            sel = self.is_ugv & (reg == 0)
            lam = lam.copy()
            lam[sel] *= self.cfg["burst_mult"]
        return lam

    def _generate_and_offload(self):
        rng, t = self.rng, float(self.t)
        lam = self._rates()
        n_new = rng.poisson(lam)
        devs = np.repeat(np.arange(self.N), n_new)
        if len(devs) == 0:
            return
        rng.shuffle(devs)
        reg = self.device_region()
        pi = S.PHASES.index(self.phase())
        U = rng.rand(4, len(devs))
        for k, n in enumerate(devs):
            ty = self.dtype[n]
            d = S.DEVICE_TYPES[ty]
            svc = int(np.searchsorted(self.cdf[ty, reg[n], pi], U[0, k]))
            svc = min(svc, S.K - 1)
            if self.is_ugv[n]:
                svc = S.UGV_SERVICE
            pc = d["prio"]
            prio = pc[int(U[1, k] * len(pc))]
            lo, hi = d["data"]
            bits = (lo + (hi - lo) * U[2, k]) * 8e6
            lo, hi = d["gcyc"]
            cyc = (lo + (hi - lo) * U[3, k]) * 1e9
            g = Group(t, t + S.DEADLINE[prio], prio, svc, bits, cyc)
            self.m["gen"] += 1
            self.m["gen_p"][prio] += 1
            self.global_counts[svc] += 1
            cov_m = np.nonzero(self.cov[n])[0]
            slot_i = self.t % self.Wmax
            for m in cov_m:
                self.h_req[slot_i, m, svc] = 1.0
                self.recent_n[self.t % 5, m] += 1
                if prio >= 4:
                    self.recent_hp[self.t % 5, m] += 1
            self._offload(n, g, cov_m)

    def _est(self, m, n, g, t):
        """Device-side expected latency of offloading g to UAV m."""
        tr = g.bits / (S.R_MAX / (1 + self.dist[n, m] / S.D0))
        arr = t + tr
        if self.cache[m, g.svc]:
            # non-preemptive priority queue: only work of equal or higher priority is ahead
            backlog = sum(c.g.cyc for c in self.queues[m] if c.g.prio >= g.prio) / S.F_UAV
            start = max(arr, self.cpu_free[m]) + backlog
            return start + g.cyc / S.F_UAV - t, arr
        start = max(arr, self.bh_free[m])
        return start + g.bits / S.R_CLOUD + S.SAT_RTT + g.cyc / S.F_CLOUD - t, arr

    def _offload(self, n, g, cov_m):
        t = float(self.t)
        cands = []
        if self.cfg["offload"] == "nearest_shortest":
            ok = [m for m in cov_m if len(self.queues[m]) < S.Q_MAX]
            if ok:
                m = min(ok, key=lambda x: (len(self.queues[x]), self.dist[n, x]))
                est, arr = self._est(m, n, g, t)
                cands = [(est, m, arr)]
        else:
            for m in cov_m:
                if len(self.queues[m]) >= S.Q_MAX and self.cache[m, g.svc]:
                    continue
                est, arr = self._est(m, n, g, t)
                cands.append((est, m, arr))
            cands.sort()
        loc_start = max(t, self.local_free[n])
        loc_lat = loc_start + g.cyc / self.f_loc[n] - t
        if not cands or loc_lat < cands[0][0]:
            fin = loc_start + g.cyc / self.f_loc[n]
            self.local_free[n] = fin
            g.primary = -1
            self.m["local"] += 1
            self._resolve(g, fin)
            return
        use_dual = (self.cfg["dual_link"] and g.prio >= 4 and len(cands) >= 2
                    and self.cfg["offload"] == "latency")
        chosen = cands[:2] if use_dual else cands[:1]
        g.n_copies = len(chosen)
        g.dual = use_dual
        g.primary = chosen[0][1]
        for _, m, arr in chosen:
            self._to_uav(m, g, arr)

    def _to_uav(self, m, g, arr):
        if m == g.primary:
            g.path = "hit" if self.cache[m, g.svc] else "miss"
        if self.cache[m, g.svc]:
            self.hits += 1
            self.m["hits"] += 1
            if len(self.queues[m]) >= S.Q_MAX:
                self.m["rejected"] += 1
                self._resolve(g, None)
                return
            self.seq += 1
            self.queues[m].append(Copy(g, arr, self.seq))
        else:
            self.misses += 1
            self.m["misses"] += 1
            start = max(arr, self.bh_free[m])
            fin = start + g.bits / S.R_CLOUD
            self.bh_free[m] = fin
            self.m["backhaul_mb"] += g.bits / 8e6
            self._resolve(g, fin + S.SAT_RTT + g.cyc / S.F_CLOUD)
        si = self.t % self.Wmax
        self.h_psum[si, m, g.svc] += g.prio
        self.h_cnt[si, m, g.svc] += 1

    def _run_cpu(self, m, t_end):
        q = self.queues[m]
        if not self.active[m]:
            for c in q:
                self._resolve(c.g, None)
            self.queues[m] = []
            return
        cur = max(self.cpu_free[m], t_end - S.SLOT)
        if cur >= t_end:
            return
        while q:
            ready = [c for c in q if c.arr <= cur]
            if not ready:
                nxt = min(c.arr for c in q)
                if nxt >= t_end:
                    break
                cur = nxt
                continue
            c = max(ready, key=lambda x: (x.g.prio, -x.g.gen, -x.seq))
            q.remove(c)
            g = c.g
            if g.credited and g.best <= cur:           # twin copy already done
                g.n_out += 1
                continue
            if cur > g.dl:
                self._resolve(g, None)
                continue
            fin = cur + g.cyc / S.F_UAV
            e = S.KAPPA * S.F_UAV ** 2 * g.cyc
            if self.cfg["enforce_energy"] and self.energy_left[m] < e:
                self._resolve(g, None)
                continue
            self.e_slot += e
            self.m["e_comp"] += e
            self.energy_left[m] -= e
            self._resolve(g, fin)
            cur = fin
            if cur >= t_end:
                break
        self.cpu_free[m] = max(cur, self.cpu_free[m])

    def _purge_expired(self, now):
        for m in range(self.M):
            keep = []
            for c in self.queues[m]:
                if c.g.dl < now and c.arr <= now:
                    if c.g.credited:
                        c.g.n_out += 1
                    else:
                        self._resolve(c.g, None)
                else:
                    keep.append(c)
            self.queues[m] = keep

    def _activate_prefetch(self, now):
        for m, pending in enumerate(self.pending_cache):
            if pending is not None and pending[0] <= now:
                self.cache[m] = pending[1]
                self.tmpl_id[m] = pending[2]
                self.pending_cache[m] = None

    def _resolve(self, g, fin):
        # Dispatch results chronologically only after all UAVs have advanced.
        when = g.dl if fin is None or fin > g.dl else fin
        self.event_seq += 1
        heapq.heappush(self.events, (when, self.event_seq, g, fin))

    def _flush_events(self, now):
        while self.events and self.events[0][0] <= now:
            _, _, g, fin = heapq.heappop(self.events)
            self._settle(g, fin)

    def _settle(self, g, fin):
        g.n_out += 1
        if fin is not None:
            g.best = min(g.best, fin)
        if g.credited:
            return
        success = g.best <= g.dl
        if success or g.n_out >= g.n_copies:
            g.credited = True
            p = g.prio
            lat = min(g.best, g.dl) - g.gen
            mm = self.m
            mm["lat_sum"] += lat
            mm["resolved"] += 1
            w = 30.0 if self.cfg["reward_no_prio"] else 10.0 * p
            z = 15.0 if self.cfg["reward_no_prio"] else 5.0 * p
            if success:
                mm["done"] += 1
                mm["done_p"][p] += 1
                self.r_task += w
            else:
                self.r_task -= z
                key = ("hp_" if p >= 4 else "lp_") + g.path + ("_drop" if g.best == math.inf else "_late")
                mm["fail"][key] = mm["fail"].get(key, 0) + 1
            if g.dual:
                mm["dual_n"] += 1
                mm["dual_ok"] += int(success)
            elif p >= 4 and g.primary >= 0:
                mm["single_hp_n"] += 1
                mm["single_hp_ok"] += int(success)
            if g.primary >= 0:
                i = self.t % 5
                self.recent_lat[i, g.primary] += lat
                self.recent_latn[i, g.primary] += 1

    def _drain(self):
        """Settle remaining tasks after arrivals stop."""
        end = self.T + self.cfg["drain"]
        t = float(self.T)
        while t < end and (any(self.queues) or self.events):
            t += S.SLOT
            for m in range(self.M):
                self._run_cpu(m, t)
            self._purge_expired(t)
            self._flush_events(t)
        for m in range(self.M):
            for c in self.queues[m]:
                if not c.g.credited:
                    self._resolve(c.g, None)
            self.queues[m] = []
        self._flush_events(float("inf"))

    # predictor
    def predict_cache(self, m):
        """Five-step parameterized prediction (Section 4.2.2)."""
        W, delta = self.cfg["W"], self.cfg["delta"]
        t = self.t
        taus = np.arange(t - W, t)
        valid = taus >= 0
        idx = taus % self.Wmax
        w = np.exp(-delta * (t - taus)) * valid
        req = self.h_req[idx, m]                          # [W, K]
        num = (w[:, None] * req).sum(0)
        den = (w * req.max(1)).sum()
        f_hist = num / den if den > 0 else np.zeros(S.K)
        # Step 2: target region of covered devices
        cov = np.nonzero(self.cov[:, m])[0]
        if len(cov):
            fut = self.pos[cov] + self.vel[cov] * self.cfg["pred_horizon"]
            r = self.device_region(fut, self.nom_centers)
            wr = self.wr_table[self.phase()][r]
            f_pred = (self.region_mask[r] * wr[:, None]).mean(0)
        else:
            f_pred = np.zeros(S.K)
        # Step 3: priority weight
        ps = (self.h_psum[idx, m] * valid[:, None]).sum(0)
        pc = (self.h_cnt[idx, m] * valid[:, None]).sum(0)
        rho = np.where(pc > 0, ps / np.maximum(pc, 1) / S.P_MAX, 0.0)
        a, b, g = self.params[m]
        score = a * f_hist + b * f_pred + g * rho
        score = score + 1e-6 * S.RANK ** -1.0            # deterministic tie-break
        return knapsack(score, self.size)

    # observations
    def obs(self):
        M, N = self.M, self.N
        o = np.zeros((M, OBS_DIM), dtype=np.float32)
        ql = np.array([len(q) for q in self.queues], dtype=float) / S.Q_MAX
        lam = self._rates()
        J = jaccard_matrix(self.cache)
        ud = np.sqrt(((self.upos[:, None] - self.upos[None]) ** 2).sum(-1))
        for m in range(M):
            o[m, 0:2] = self.upos[m] / S.L
            o[m, 2] = 1.0
            o[m, 3] = self.energy_left[m] / S.E_MAX
            o[m, 4] = ql[m]
            o[m, 5:35] = self.cache[m]
            if self.tmpl_id is not None and self.tmpl_id[m] >= 0 and self.cfg.get("template_obs"):
                o[m, 35:38] = [self.tmpl_id[m] / 10.0, 0, 0]
            else:
                o[m, 35:38] = self.params[m]
            nb = [k for k in range(M) if k != m and ud[m, k] <= S.UAV_COMM_RANGE]
            if nb:
                o[m, 38] = ql[nb].mean()
                o[m, 39] = 0.0 if self.cfg["obs_no_div"] else float((1 - J[m, nb]).mean())
            o[m, 40] = len(nb) / M
            cov = self.cov[:, m]
            o[m, 41] = cov.sum() / N
            o[m, 42] = lam[cov].mean() / 0.5 if cov.any() else 0.0
            n5 = self.recent_n[:, m].sum()
            o[m, 43] = self.recent_hp[:, m].sum() / n5 if n5 else 0.0
            ln = self.recent_latn[:, m].sum()
            o[m, 44] = (self.recent_lat[:, m].sum() / ln / 10.0) if ln else 0.0
        return o

    def state(self):
        ql = np.array([len(q) for q in self.queues], dtype=float)
        nodiv = self.cfg["obs_no_div"]
        s = np.array([
            self.energy_left.mean() / S.E_MAX,
            self.upos.std(0).mean() / S.L,
            ql.sum() / (S.Q_MAX * self.M),
            0.0 if nodiv else self.cache.any(0).sum() / S.K,
            0.0 if nodiv else 1 - mean_jaccard(self.cache),
            1.0,
            self.cov.any(1).sum() / self.N,
            ql.sum() / 100.0,
        ], dtype=np.float32)
        return s

    # summary
    def summary(self):
        mm = self.m
        gen = max(mm["gen"], 1)
        hp_gen = mm["gen_p"][4] + mm["gen_p"][5]
        hp_done = mm["done_p"][4] + mm["done_p"][5]
        lp_gen = gen - hp_gen
        lp_done = mm["done"] - hp_done
        sl = max(mm["slots"], 1)
        return dict(
            completion=100.0 * mm["done"] / gen,
            latency=mm["lat_sum"] / max(mm["resolved"], 1),
            hp_timeout=100.0 * (1 - hp_done / max(hp_gen, 1)),
            lp_timeout=100.0 * (1 - lp_done / max(lp_gen, 1)),
            hp_fail_share=100.0 * (hp_gen - hp_done) / gen,
            lp_fail_share=100.0 * (lp_gen - lp_done) / gen,
            energy_kj=(mm["e_fly"] + mm["e_comp"]) / 1e3,
            e_fly_kj=mm["e_fly"] / 1e3, e_comp_kj=mm["e_comp"] / 1e3,
            hit_rate=100.0 * mm["hits"] / max(mm["hits"] + mm["misses"], 1),
            coverage=100.0 * mm["coverage"] / sl,
            overlap=100.0 * mm["overlap"] / sl,
            load_std=mm["load_std"] / sl,
            jaccard=mm["jaccard"] / sl,
            reward=mm["reward"],
            tasks=mm["gen"],
            local_share=100.0 * mm["local"] / gen,
            rejected=mm["rejected"],
            backhaul_mb=mm["backhaul_mb"], prefetch_mb=mm["prefetch_mb"],
            n_updates=mm["n_updates"],
            dual_n=mm["dual_n"], dual_timeout=100.0 * (1 - mm["dual_ok"] / max(mm["dual_n"], 1)),
            single_hp_n=mm["single_hp_n"],
            single_hp_timeout=100.0 * (1 - mm["single_hp_ok"] / max(mm["single_hp_n"], 1)),
            burst_t=self.burst_t,
            fail=dict(mm["fail"]),
        )


# utilities
def new_metrics(M):
    return dict(gen=0, done=0, resolved=0, lat_sum=0.0, gen_p=[0] * 6, done_p=[0] * 6,
                hits=0, misses=0, local=0, rejected=0, e_fly=0.0, e_comp=0.0,
                slots=0, coverage=0.0, overlap=0.0, load_std=0.0, jaccard=0.0,
                reward=0.0, backhaul_mb=0.0, prefetch_mb=0.0, n_updates=0,
                dual_n=0, dual_ok=0, single_hp_n=0, single_hp_ok=0, fail={},
                alpha_trace=[], beta_trace=[], gamma_trace=[])


def knapsack(score, size, cap=S.C_MAX_MB):
    """Step 5: greedy filling in descending score order."""
    sel = np.zeros(len(score), dtype=bool)
    used = 0.0
    for j in np.argsort(-score, kind="stable"):
        if used + size[j] <= cap:
            sel[j] = True
            used += size[j]
    return sel


def jaccard(a, b):
    u = (a | b).sum()
    return (a & b).sum() / u if u else 0.0


def jaccard_matrix(cache):
    c = cache.astype(np.float64)
    inter = c @ c.T
    n = c.sum(1)
    union = n[:, None] + n[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def mean_jaccard(cache):
    M = len(cache)
    if M < 2:
        return 0.0
    J = jaccard_matrix(cache)
    return float(J[np.triu_indices(M, 1)].mean())


_TEMPLATES = None


def expected_demand(zone, phase):
    """Expected request volume per service in a zone and phase under the
    scenario's demand model (used only by Rule-Phase / Template-RL)."""
    zipf = S.RANK ** (-S.ZIPF_THETA)
    pi = S.PHASES.index(phase)
    dem = np.zeros(S.K)
    prio = np.zeros(S.K)
    zn = S.ZONE_NAMES[zone]
    for ti, d in enumerate(S.DEVICE_TYPES):
        share = d["zones"].get(zn, 0.0)
        if share == 0:
            continue
        base = np.ones(S.K) if d["svc"] is None else np.full(S.K, S.OFF_TYPE_AFFINITY)
        if d["svc"] is not None:
            base[d["svc"]] = 1.0
        a = base.copy()
        a[S.REGION_SERVICES[zn]] *= 1 + S.REGION_BOOST * S.PHASE_REGION_W[phase][zn]
        p = zipf * a
        p /= p.sum()
        vol = d["n"] * share * S.RATE_MULT[ti] * S.PHASE_TYPE_ACT[phase][ti]
        dem += vol * p
        prio += vol * p * np.mean(d["prio"])
    return dem, prio / np.maximum(dem, 1e-12)


def build_templates():
    """9 zone x phase templates + 1 global-popularity template."""
    global _TEMPLATES
    if _TEMPLATES is None:
        out = []
        for z in range(3):
            for p in S.PHASES:
                dem, pr = expected_demand(z, p)
                out.append(knapsack(dem * (1 + pr / S.P_MAX), S.SIZE_MB))
        tot = sum(expected_demand(z, "search")[0] for z in range(3))
        out.append(knapsack(tot, S.SIZE_MB))
        _TEMPLATES = np.array(out)
    return _TEMPLATES


N_TEMPLATES = 10
