"""Networks for scalable teams (docs/SCALABLE_TEAMS_PLAN.md, D-021). Each is one flagged change.

- `IdFreeActor` (flag `actor.no_drone_id`): the shared actor of `algos.critics.Actor` without the
  drone-ID one-hot. The same weights then act for any number of drones, and permuting the drones
  permutes the outputs.
- `PooledCritic` (flag `critic.pooled`): V(s) on `belief.render.critic_obs_pooled`, whose inputs
  have a fixed width for any team size and do not depend on the order of the drones.

The networks of `algos.critics` are unchanged; with both flags off nothing here is used.
"""
from __future__ import annotations

from torch import nn

from algos.critics import ACTIONS, HIDDEN, Trunk, ortho
from belief.render import ACTOR_CHANNELS, POOLED_BELIEF_CHANNELS, POOLED_CRITIC_CHANNELS


class IdFreeActor(nn.Module):
    """Shared actor without drone ID. Input (B, n, C, 14, 14) for any n, output (B, n, 9)."""

    def __init__(self) -> None:
        super().__init__()
        self.trunk = Trunk(ACTOR_CHANNELS)
        self.head = ortho(nn.Linear(HIDDEN, ACTIONS), 0.01)

    def forward(self, obs):
        b, n = obs.shape[:2]
        return self.head(self.trunk(obs.flatten(0, 1))).view(b, n, ACTIONS)


class PooledCritic(nn.Module):
    """V(s) on the pooled critic state (B, POOLED_CRITIC_CHANNELS, 14, 14); one value per mission."""

    per_drone = False

    def __init__(self) -> None:
        super().__init__()
        self.trunk = Trunk(POOLED_CRITIC_CHANNELS, belief_channels=POOLED_BELIEF_CHANNELS)
        self.head = ortho(nn.Linear(HIDDEN, 1), 1.0)

    def forward(self, state):
        return self.head(self.trunk(state)).squeeze(-1)
