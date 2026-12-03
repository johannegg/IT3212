"""Q-learning with a network instead of a table: the second half of the Part 3 diagnostic (table-PPO is the first half).

The same Q-learning as QAgent where it can be: one value per direction, epsilon-greedy with the same schedule, the same gamma
and training guides, and the one-step Q-learning target r + gamma * max Q(s', .). The table is replaced by the same small
network PPO's actor uses (one network for each direction's inputs), so what is learned in one situation carries over to
similar ones. Plain Q-learning with a network is known to be unstable (Sutton & Barto 2018, section 11.3, the "deadly
triad"), so the two standard DQN parts are added (Mnih et al. 2015): a replay memory and a target network. Watkins'
eligibility traces (lambda) are left out, because they do not combine with a replay memory.

replay=False is the control for the replay memory: every 4 steps the network learns from the 4 newest steps only, so each
step is used once, as in table Q-learning, instead of about 16 times (64 samples every 4 steps). Learning starts at once,
because without a memory the first 1,000 steps would otherwise never be used. The target network, Huber loss and reward
scaling are kept, so the replay memory is the only part that changes.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from .agents import mlp
from .env import OBS_DIR, ppo_view


class NetQAgent:
    """hp: lr, gamma, eps_end, eps_frac. Fixed: replay 50,000, batch 64, one update every 4 steps after 1,000, target copied every
    2,000 steps (close to PPO's rollout of 2,048), hidden 64 as PPO, Huber loss, rewards x 0.01 (the game's points are large
    for a network; a ghost is up to 1,600)."""
    REPLAY, BATCH, TRAIN_EVERY, START, TARGET_EVERY, HIDDEN, REWARD_SCALE, MAXNORM = 50_000, 64, 4, 1_000, 2_000, 64, 0.01, 10.0

    def __init__(self, hp, seed, budget, replay=True):
        self.h, self.budget, self.rng, self.steps, self.seen = hp, budget, np.random.default_rng(seed), 0, 0
        if not replay: self.REPLAY, self.BATCH, self.START = self.TRAIN_EVERY, self.TRAIN_EVERY, self.TRAIN_EVERY   # memory = the 4 newest steps
        torch.manual_seed(seed); self.net = mlp(OBS_DIR, self.HIDDEN, 1, 1.0); self.target = copy.deepcopy(self.net)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=hp["lr"])
        N = self.REPLAY; self.o, self.o2 = np.zeros((N, 4, OBS_DIR), np.float32), np.zeros((N, 4, OBS_DIR), np.float32)
        self.a, self.r, self.d = np.zeros(N, np.int64), np.zeros(N, np.float32), np.zeros(N, np.float32)

    def state(self, game): return ppo_view(game)[0]

    @torch.no_grad()
    def _q(self, s): return self.net(torch.from_numpy(s)).squeeze(-1).numpy()

    def epsilon(self):
        return 1.0 + min(1.0, self.steps / max(1, int(self.h["eps_frac"] * self.budget))) * (self.h["eps_end"] - 1.0)

    def greedy(self, s):
        v = self._q(s); b = np.flatnonzero(v == v.max())
        return int(b[0]) if len(b) == 1 else int(self.rng.choice(b))

    def act(self, s):
        if self.rng.random() < self.epsilon():
            a = int(self.rng.integers(4)); v = self._q(s); return a, bool(v[a] == v.max())
        return self.greedy(s), True

    def update(self, s, a, r, s2, terminal, was_greedy):
        i = self.seen % self.REPLAY; self.o[i], self.a[i], self.r[i], self.o2[i], self.d[i] = s, a, r * self.REWARD_SCALE, s2, float(terminal)
        self.seen += 1
        if self.seen >= self.START and self.seen % self.TRAIN_EVERY == 0: self._learn()
        if self.seen % self.TARGET_EVERY == 0: self.target.load_state_dict(self.net.state_dict())

    def _learn(self):
        j = np.arange(self.REPLAY) if self.BATCH == self.REPLAY else self.rng.integers(min(self.seen, self.REPLAY), size=self.BATCH)
        O, O2 = torch.from_numpy(self.o[j]), torch.from_numpy(self.o2[j]); A, R, D = torch.from_numpy(self.a[j]), torch.from_numpy(self.r[j]), torch.from_numpy(self.d[j])
        q = self.net(O).squeeze(-1).gather(1, A[:, None]).squeeze(1)
        with torch.no_grad(): y = R + self.h["gamma"] * (1 - D) * self.target(O2).squeeze(-1).max(1).values
        loss = nn.functional.smooth_l1_loss(q, y)
        self.opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), self.MAXNORM); self.opt.step()

    def end_game(self): pass

    def values(self, game): return self._q(self.state(game))

    def save(self, path): torch.save(self.net.state_dict(), path)
    def load(self, path): self.net.load_state_dict(torch.load(path)); self.target.load_state_dict(self.net.state_dict())
