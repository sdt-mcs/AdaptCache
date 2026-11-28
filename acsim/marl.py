"""QMIX, independent Q-learning and sequential control policies."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import OBS_DIM, STATE_DIM, N_TEMPLATES

# action adapters
ADAPTERS = {
    # name: (n_actions, decode(flat int array) -> dict for env.step)
    "param": (126, lambda a: dict(move=a // 14, flag=(a % 14) // 7, param=a % 7)),
    "fixed": (18, lambda a: dict(move=a // 2, flag=a % 2)),
    "template": (9 * (N_TEMPLATES + 1),
                 lambda a: dict(move=a // (N_TEMPLATES + 1), template=a % (N_TEMPLATES + 1) - 1)),
    "move": (9, lambda a: dict(move=a)),
    "cacheonly": (14, lambda a: dict(flag=a // 7, param=a % 7)),
}


class MultiMLP(nn.Module):
    """M independent MLPs evaluated in one batched call (separate theta_m)."""

    def __init__(self, M, sizes):
        super().__init__()
        self.Ws = nn.ParameterList()
        self.bs = nn.ParameterList()
        for i, o in zip(sizes[:-1], sizes[1:]):
            w = torch.empty(M, i, o)
            for m in range(M):
                nn.init.kaiming_uniform_(w[m].T, a=5 ** 0.5)
            self.Ws.append(nn.Parameter(w))
            self.bs.append(nn.Parameter(torch.zeros(M, 1, o)))

    def forward(self, x):                      # x: [B, M, in]
        h = x.transpose(0, 1)                  # [M, B, in]
        n = len(self.Ws)
        for k, (W, b) in enumerate(zip(self.Ws, self.bs)):
            h = torch.baddbmm(b, h, W)
            if k < n - 1:
                h = F.relu(h)
        return h.transpose(0, 1)               # [B, M, out]


class QMixer(nn.Module):
    def __init__(self, M, state_dim=STATE_DIM, embed=64):
        super().__init__()
        self.M, self.embed = M, embed
        self.hw1 = nn.Linear(state_dim, M * embed)
        self.hb1 = nn.Linear(state_dim, embed)
        self.hw2 = nn.Linear(state_dim, embed)
        self.hb2 = nn.Sequential(nn.Linear(state_dim, embed), nn.ReLU(), nn.Linear(embed, 1))

    def forward(self, q, s):                   # q [B, M], s [B, S]
        B = q.shape[0]
        w1 = torch.abs(self.hw1(s)).view(B, self.M, self.embed)
        b1 = self.hb1(s).view(B, 1, self.embed)
        h = F.elu(torch.bmm(q.view(B, 1, self.M), w1) + b1)
        w2 = torch.abs(self.hw2(s)).view(B, self.embed, 1)
        return (torch.bmm(h, w2).view(B, 1) + self.hb2(s)).view(B)


class Replay:
    def __init__(self, cap, M):
        self.cap, self.n, self.i = cap, 0, 0
        self.o = np.zeros((cap, M, OBS_DIM), np.float32)
        self.o2 = np.zeros((cap, M, OBS_DIM), np.float32)
        self.s = np.zeros((cap, STATE_DIM), np.float32)
        self.s2 = np.zeros((cap, STATE_DIM), np.float32)
        self.a = np.zeros((cap, M), np.int64)
        self.r = np.zeros(cap, np.float32)
        self.done = np.zeros(cap, np.float32)

    def add(self, o, s, a, r, o2, s2, done=False):
        i = self.i
        self.o[i], self.s[i], self.a[i], self.r[i], self.o2[i], self.s2[i] = o, s, a, r, o2, s2
        self.done[i] = float(done)
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, B, rng):
        idx = rng.randint(0, self.n, B)
        t = torch.from_numpy
        return (t(self.o[idx]), t(self.s[idx]), t(self.a[idx]), t(self.r[idx]),
                t(self.o2[idx]), t(self.s2[idx]), t(self.done[idx]))


class ValueLearner:
    """mixer='qmix' -> QMIX; mixer=None -> independent Q-learning."""
    needs_training = True

    def __init__(self, M, adapter="param", mixer="qmix", seed=0, lr=1e-4, gamma=0.99,
                 batch=32, buffer=10000, train_every=10, target_every=200, tau=0.005,
                 eps_start=1.0, eps_end=0.05, eps_decay=0.995, hidden=128,
                 reward_scale=0.01, frozen_move=None, name=None):
        torch.manual_seed(seed)
        self.rng = np.random.RandomState(seed + 7)
        self.M = M
        self.adapter = adapter
        self.nA, self.decode = ADAPTERS[adapter]
        self.q = MultiMLP(M, [OBS_DIM, hidden, hidden, self.nA])
        self.qt = MultiMLP(M, [OBS_DIM, hidden, hidden, self.nA])
        self.qt.load_state_dict(self.q.state_dict())
        params = list(self.q.parameters())
        self.mix = self.mixt = None
        if mixer == "qmix":
            self.mix, self.mixt = QMixer(M), QMixer(M)
            self.mixt.load_state_dict(self.mix.state_dict())
            params += list(self.mix.parameters())
        self.opt = torch.optim.Adam(params, lr=lr)
        self.gamma, self.batch, self.tau = gamma, batch, tau
        self.train_every, self.target_every = train_every, target_every
        self.eps, self.eps_end, self.eps_decay = eps_start, eps_end, eps_decay
        self.buf = Replay(buffer, M)
        self.rs = reward_scale
        self.steps = 0
        self.frozen_move = frozen_move           # Seq-DQN stage 2
        self.name = name or adapter
        self.losses = []

    def greedy(self, obs):
        with torch.no_grad():
            return self.q(torch.from_numpy(obs).unsqueeze(0))[0].argmax(-1).numpy()

    def act(self, env, obs, state, explore=True):
        a = self.greedy(obs)
        if explore:
            rnd = self.rng.rand(self.M) < self.eps
            a = np.where(rnd, self.rng.randint(0, self.nA, self.M), a)
        self._last = a
        out = self.decode(a)
        if self.frozen_move is not None:
            out.update(self.frozen_move.decode(self.frozen_move.greedy(obs)))
        return out

    def observe(self, o, s, r, o2, s2, done=False):
        self.buf.add(o, s, self._last, r * self.rs, o2, s2, done)
        self.steps += 1
        if self.steps % self.train_every == 0 and self.buf.n >= self.batch:
            self._update()
        if self.steps % self.target_every == 0:
            self._soft_update()

    def end_episode(self):
        self.eps = max(self.eps_end, self.eps * self.eps_decay)

    def _update(self):
        o, s, a, r, o2, s2, done = self.buf.sample(self.batch, self.rng)
        q = self.q(o).gather(2, a.unsqueeze(-1)).squeeze(-1)          # [B, M]
        with torch.no_grad():
            q2 = self.qt(o2).max(-1)[0]                               # [B, M]
        if self.mix is not None:
            qtot = self.mix(q, s)
            with torch.no_grad():
                y = r + self.gamma * (1 - done) * self.mixt(q2, s2)
            loss = F.mse_loss(qtot, y)
        else:
            y = r.unsqueeze(1) + self.gamma * (1 - done.unsqueeze(1)) * q2
            loss = F.mse_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_([p for g in self.opt.param_groups for p in g["params"]], 10.0)
        self.opt.step()
        self.losses.append(loss.item())

    def _soft_update(self):
        pairs = [(self.q, self.qt)] + ([(self.mix, self.mixt)] if self.mix is not None else [])
        with torch.no_grad():
            for net, tgt in pairs:
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - self.tau).add_(self.tau * p)

    def state_dict(self):
        d = {"q": self.q.state_dict()}
        if self.mix is not None:
            d["mix"] = self.mix.state_dict()
        return d

    def load_state_dict(self, d):
        self.q.load_state_dict(d["q"])
        if self.mix is not None and "mix" in d:
            self.mix.load_state_dict(d["mix"])
