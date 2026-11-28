"""Random, centroid-based and mission-phase controllers."""
import numpy as np
from . import scenario as S
from .env import MOVE_VEC, knapsack, N_MOVE


def move_toward(cur, tgt):
    """Pick the 1-of-9 discrete move that brings `cur` closest to `tgt`."""
    d = tgt - cur
    if np.linalg.norm(d) < S.DELTA_D:
        return 0
    cand = cur[None] + MOVE_VEC * S.DELTA_D
    return int(np.argmin(((cand - tgt[None]) ** 2).sum(1)))


def destination(env, cur, target):
    if env.cfg["movement"] == "direction":
        return move_toward(cur, target)
    points = np.array([(x, y) for x in (250., 500., 750.) for y in (250., 500., 750.)])
    return int(((points - target) ** 2).sum(1).argmin())


class RandomPolicy:
    name = "random"
    needs_training = False

    def __init__(self, seed=0):
        self.rng = np.random.RandomState(seed)

    def act(self, env, obs, state, explore=False):
        a = self.rng.randint(0, 126, env.M)
        return dict(move=a // 14, flag=(a % 14) // 7, param=a % 7)


class GreedyPolicy:
    """Centroid mobility, LFU caching by global request frequency,
    offloading to the covering UAV with the shortest queue (env cfg)."""
    name = "greedy"
    needs_training = False
    env_overrides = dict(offload="nearest_shortest")
    refresh = 100

    def act(self, env, obs, state, explore=False):
        M = env.M
        nearest = np.argmin(env.dist, 1)
        move = np.zeros(M, int)
        for m in range(M):
            mine = env.pos[nearest == m]
            if len(mine):
                move[m] = destination(env, env.upos[m], mine.mean(0))
        over = None
        if env.t % self.refresh == 0 and env.global_counts.sum() > 0:
            c = knapsack(env.global_counts + 1e-6 * S.RANK ** -1.0, env.size)
            over = {m: c for m in range(M)}
        return dict(move=move, cache_override=over)


def zone_assignment(M):
    """UAV -> zone: one per zone first, extra UAVs by device share."""
    order = [0, 1, 2]
    share = np.array([0.45, 0.30, 0.25])   # collapse, medical, depot device shares
    zones = list(order[:min(M, 3)])
    cnt = np.bincount(zones, minlength=3).astype(float)
    while len(zones) < M:
        z = int(np.argmax(share / (cnt + 1)))
        zones.append(z)
        cnt[z] += 1
    return zones


def station_points(M):
    """Hover points: zone centres; several UAVs on one zone are spread 150 m apart."""
    zones = zone_assignment(M)
    pts, seen = [], {}
    for z in zones:
        k = seen.get(z, 0)
        seen[z] = k + 1
        c = S.ZONES[S.ZONE_NAMES[z]].copy()
        if k > 0:
            ang = 2 * np.pi * (k - 1) / 4
            c = c + 150 * np.array([np.cos(ang), np.sin(ang)])
        pts.append(np.clip(c, 0, S.L))
    return zones, pts


class RulePhasePolicy:
    """Select zone destinations and cache templates from the mission phase."""
    name = "rule"
    needs_training = False

    def __init__(self):
        self.zones = None

    def act(self, env, obs, state, explore=False):
        M = env.M
        if self.zones is None or len(self.zones) != M:
            self.zones, self.pts = station_points(M)
        ph = env.phase()
        pi = S.PHASES.index(ph)
        move = np.zeros(M, int)
        tmpl = np.full(M, -1)
        for m in range(M):
            tgt = self.pts[m]
            if ph == "rotation" and self.zones[m] == 0:
                tgt = S.REST_POINT + (tgt - S.ZONES["collapse"])
            move[m] = destination(env, env.upos[m], tgt)
            want = self.zones[m] * 3 + pi
            if env.tmpl_id[m] != want:
                tmpl[m] = want
        return dict(move=move, template=tmpl)
