"""Discrete-action MAPPO and MADDPG baselines."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import OBS_DIM, STATE_DIM
from .marl import ADAPTERS, MultiMLP


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class MAPPO:
    """Shared actor with agent-id input, centralized critic V(s, o_1..o_M).
    One PPO update per episode (1000 slots)."""
    needs_training = True

    def __init__(self, M, adapter="param", seed=0, lr=5e-4, gamma=0.99, lam=0.95,
                 clip=0.2, epochs=5, minibatches=4, ent=0.01, hidden=128, reward_scale=0.01,
                 name="mappo"):
        torch.manual_seed(seed)
        self.rng = np.random.RandomState(seed + 7)
        self.M = M
        self.nA, self.decode = ADAPTERS[adapter]
        self.actor = mlp(OBS_DIM + M, hidden, self.nA)
        self.critic = mlp(STATE_DIM + M * OBS_DIM, hidden, 1)
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.mb, self.ent = epochs, minibatches, ent
        self.rs = reward_scale
        self.eye = torch.eye(M)
        self.name = name
        self.eps = 0.0
        self._reset_roll()

    def _reset_roll(self):
        self.R = dict(o=[], s=[], a=[], lp=[], r=[], v=[])

    def _ain(self, o):                                     # o [B, M, OBS]
        B = o.shape[0]
        return torch.cat([o, self.eye.expand(B, -1, -1)], -1)

    def _cin(self, o, s):
        return torch.cat([s, o.reshape(o.shape[0], -1)], -1)

    def act(self, env, obs, state, explore=True):
        o = torch.from_numpy(obs).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(self._ain(o))[0]
            if explore:
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                self._lp = dist.log_prob(a).numpy()
                self._v = float(self.critic(self._cin(o, torch.from_numpy(state).unsqueeze(0))))
            else:
                a = logits.argmax(-1)
        a = a.numpy()
        self._last = a
        return self.decode(a)

    def observe(self, o, s, r, o2, s2, done=False):
        R = self.R
        R["o"].append(o); R["s"].append(s); R["a"].append(self._last)
        R["lp"].append(self._lp); R["r"].append(r * self.rs); R["v"].append(self._v)
        self._s2, self._o2, self._done = s2, o2, done

    def end_episode(self):
        R = self.R
        o = torch.tensor(np.array(R["o"]))
        s = torch.tensor(np.array(R["s"]))
        a = torch.tensor(np.array(R["a"]))
        lp_old = torch.tensor(np.array(R["lp"]))
        r = np.array(R["r"], np.float32)
        v = np.array(R["v"], np.float32)
        with torch.no_grad():
            v_last = float(self.critic(self._cin(torch.from_numpy(self._o2).unsqueeze(0),
                                                 torch.from_numpy(self._s2).unsqueeze(0))))
        T = len(r)
        adv = np.zeros(T, np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            nv = (0.0 if self._done else v_last) if t == T - 1 else v[t + 1]
            delta = r[t] + self.gamma * nv - v[t]
            gae = delta + self.gamma * self.lam * gae
            adv[t] = gae
        ret = torch.tensor(adv + v)
        adv = torch.tensor((adv - adv.mean()) / (adv.std() + 1e-8))
        idx = np.arange(T)
        for _ in range(self.epochs):
            self.rng.shuffle(idx)
            for chunk in np.array_split(idx, self.mb):
                c = torch.from_numpy(chunk)
                logits = self.actor(self._ain(o[c]))
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(a[c])
                ratio = torch.exp(lp - lp_old[c])
                A = adv[c].unsqueeze(1)
                pl = -torch.min(ratio * A, torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * A).mean()
                vl = F.mse_loss(self.critic(self._cin(o[c], s[c])).squeeze(-1), ret[c])
                loss = pl + 0.5 * vl - self.ent * dist.entropy().mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), 10.0)
                self.opt.step()
        self._reset_roll()

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def load_state_dict(self, d):
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])


class MADDPG:
    """Per-agent actors (Gumbel-softmax) and per-agent centralized critics
    Q_m(s, o_1..o_M, a_1..a_M)."""
    needs_training = True

    def __init__(self, M, adapter="param", seed=0, lr_actor=1e-4, lr_critic=1e-3, gamma=0.99,
                 tau=0.01, batch=128, buffer=50000, train_every=10, hidden=128,
                 reward_scale=0.01, name="maddpg"):
        torch.manual_seed(seed)
        self.rng = np.random.RandomState(seed + 7)
        self.M = M
        self.nA, self.decode = ADAPTERS[adapter]
        cin = STATE_DIM + M * OBS_DIM + M * self.nA
        self.actor = MultiMLP(M, [OBS_DIM, hidden, hidden, self.nA])
        self.actor_t = MultiMLP(M, [OBS_DIM, hidden, hidden, self.nA])
        self.critic = MultiMLP(M, [cin, hidden, hidden, 1])
        self.critic_t = MultiMLP(M, [cin, hidden, hidden, 1])
        self.actor_t.load_state_dict(self.actor.state_dict())
        self.critic_t.load_state_dict(self.critic.state_dict())
        self.oa = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.oc = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.gamma, self.tau, self.batch, self.train_every = gamma, tau, batch, train_every
        self.rs = reward_scale
        self.cap, self.n, self.i = buffer, 0, 0
        self.B_o = np.zeros((buffer, M, OBS_DIM), np.float32)
        self.B_o2 = np.zeros((buffer, M, OBS_DIM), np.float32)
        self.B_s = np.zeros((buffer, STATE_DIM), np.float32)
        self.B_s2 = np.zeros((buffer, STATE_DIM), np.float32)
        self.B_a = np.zeros((buffer, M), np.int64)
        self.B_r = np.zeros(buffer, np.float32)
        self.B_done = np.zeros(buffer, np.float32)
        self.steps = 0
        self.name = name
        self.eps = 0.0

    def act(self, env, obs, state, explore=True):
        with torch.no_grad():
            logits = self.actor(torch.from_numpy(obs).unsqueeze(0))[0]
            if explore:
                a = F.gumbel_softmax(logits, hard=True).argmax(-1)
            else:
                a = logits.argmax(-1)
        a = a.numpy()
        self._last = a
        return self.decode(a)

    def observe(self, o, s, r, o2, s2, done=False):
        i = self.i
        self.B_o[i], self.B_s[i], self.B_a[i], self.B_r[i] = o, s, self._last, r * self.rs
        self.B_o2[i], self.B_s2[i] = o2, s2
        self.B_done[i] = float(done)
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)
        self.steps += 1
        if self.steps % self.train_every == 0 and self.n >= self.batch:
            self._update()

    def _cin(self, s, o, a1h):
        B = s.shape[0]
        x = torch.cat([s, o.reshape(B, -1), a1h.reshape(B, -1)], -1)
        return x.unsqueeze(1).expand(-1, self.M, -1)

    def _update(self):
        idx = self.rng.randint(0, self.n, self.batch)
        t = torch.from_numpy
        o, s, a, r = t(self.B_o[idx]), t(self.B_s[idx]), t(self.B_a[idx]), t(self.B_r[idx])
        o2, s2 = t(self.B_o2[idx]), t(self.B_s2[idx])
        a1h = F.one_hot(a, self.nA).float()
        with torch.no_grad():
            a2 = F.one_hot(self.actor_t(o2).argmax(-1), self.nA).float()
            y = r.unsqueeze(1) + self.gamma * (1 - t(self.B_done[idx]).unsqueeze(1)) * self.critic_t(self._cin(s2, o2, a2)).squeeze(-1)
        q = self.critic(self._cin(s, o, a1h)).squeeze(-1)
        lc = F.mse_loss(q, y)
        self.oc.zero_grad(); lc.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0); self.oc.step()
        logits = self.actor(o)
        g = F.gumbel_softmax(logits, hard=True)                       # [B, M, A]
        qs = []
        for m in range(self.M):
            mask = torch.zeros(1, self.M, 1)
            mask[0, m, 0] = 1.0
            joint = mask * g + (1 - mask) * a1h
            qs.append(self.critic(self._cin(s, o, joint))[:, m, 0])
        la = -torch.stack(qs, 1).mean() + 1e-3 * (logits ** 2).mean()
        self.oa.zero_grad(); la.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0); self.oa.step()
        with torch.no_grad():
            for net, tgt in ((self.actor, self.actor_t), (self.critic, self.critic_t)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - self.tau).add_(self.tau * p)

    def end_episode(self):
        pass

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def load_state_dict(self, d):
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])
