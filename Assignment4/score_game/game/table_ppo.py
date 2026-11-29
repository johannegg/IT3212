"""PPO with a table instead of a network: the Part 3 diagnostic experiment.

Everything is PPO (rollout, epochs, clipping, GAE, entropy, the update code in PPOAgent.update), but the actor and the critic
are lookup tables, so nothing learned in one situation carries over to another, the same as in the Q-learning table.
  * Actor: one logit per direction row, keyed exactly like a Q-learning table row (q_keys).
  * Critic: one value per situation (the four direction rows together).
The rows are numbered as they are first seen. PPOAgent.update is reused unchanged: the row numbers are passed where the
network would get the observation, and TableNet offers the same dist/value calls as Net.
"""
from __future__ import annotations

import pickle

import torch
import torch.nn as nn

from .agents import PPOAgent
from .env import q_keys

ACTOR_ROWS, CRITIC_ROWS = 1 << 17, 1 << 20       # far above what 300,000 steps fill; the agent stops with an error if reached


class TableNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Embedding(ACTOR_ROWS, 1); self.critic = nn.Embedding(CRITIC_ROWS, 1)
        nn.init.zeros_(self.actor.weight); nn.init.zeros_(self.critic.weight)     # start: all directions equally likely, value 0

    def dist(self, o, order):
        return torch.distributions.Categorical(logits=self.actor(o[:, :4].long()).squeeze(-1))

    def value(self, o, order): return self.critic(o[:, 4].long()).squeeze(-1)


class TablePPOAgent(PPOAgent):
    """hp as PPOAgent. o = [row of UP, RIGHT, LEFT, DOWN, situation] (row numbers; float32 is exact below 2**24)."""

    def __init__(self, hp, seed, shared=True):
        super().__init__(hp, seed, shared)
        self.net = TableNet(); self.rows, self.states = {}, {}
        self.opt = torch.optim.Adam(self.net.parameters(), lr=hp["lr"], eps=1e-5)

    def _number(self, table, key, limit):
        i = table.get(key)
        if i is None:
            i = table[key] = len(table)
            if i >= limit: raise RuntimeError("table full: raise ACTOR_ROWS / CRITIC_ROWS")
        return i

    def _view(self, game):
        keys = q_keys(game)
        o = [self._number(self.rows, k, ACTOR_ROWS) for k in keys] + [self._number(self.states, keys, CRITIC_ROWS)]
        return torch.tensor([o], dtype=torch.float32)

    @torch.no_grad()
    def act(self, game, mode="sampled"):
        O = self._view(game); d = self.net.dist(O, None)
        a = int(torch.multinomial(d.probs, 1, generator=self.gen)) if mode == "sampled" else int(d.probs.argmax(-1))
        return a, (O[0].numpy(), list(range(4)), float(d.log_prob(torch.tensor([a]))), float(self.net.value(O, None)))

    @torch.no_grad()
    def probs(self, game): return self.net.dist(self._view(game), None).probs.squeeze(0).numpy()

    @torch.no_grad()
    def value_now(self, game): return float(self.net.value(self._view(game), None))

    def save(self, path):
        torch.save(self.net.state_dict(), path)
        pickle.dump((self.rows, self.states), open(str(path) + ".keys", "wb"))

    def load(self, path):
        self.net.load_state_dict(torch.load(path)); self.rows, self.states = pickle.load(open(str(path) + ".keys", "rb"))
