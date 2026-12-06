"""Networks for scalable teams (docs/SCALABLE_TEAMS_PLAN.md, D-021). Each is one flagged change.

- `IdFreeActor` (flag `actor.no_drone_id`): the shared actor of `algos.critics.Actor` without the
  drone-ID one-hot. The same weights then act for any number of drones, and permuting the drones
  permutes the outputs.
- `PooledCritic` (flag `critic.pooled`): V(s) on `belief.render.critic_obs_pooled`, whose inputs
  have a fixed width for any team size and do not depend on the order of the drones.

- `SizeFreeActor` / `SizeFreeCritic` (flag `net.size_free`, EXP-012, D-027; needs both flags
  above): the same convolution trunk, with the flatten + linear layer that fixes the 14 x 14 grid
  replaced by pooling, so the networks read any map size (docs/SCALABLE_TEAMS_PLAN.md, Gate S2).

The networks of `algos.critics` are unchanged; with these flags off nothing here is used.
"""
from __future__ import annotations

import math

import torch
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


POSITION_CHANNEL = 1        # belief.render.actor_obs: local belief, own position, recency, time
FEATURES = 32


class SizeFreeTrunk(nn.Module):
    """Trunk's three 3 x 3 convolutions (32 channels, padding 1) on a grid of any size. The first
    `belief_channels` channels enter as log1p(cells * p), cells = H * W of the input grid (196 on
    the 42 m map, as in Trunk). Returns feature maps (B, 32, H, W)."""

    def __init__(self, channels: int, belief_channels: int = 1) -> None:
        super().__init__()
        self.belief_channels = belief_channels
        g = math.sqrt(2)
        self.conv = nn.Sequential(
            ortho(nn.Conv2d(channels, FEATURES, 3, padding=1), g), nn.ReLU(),
            ortho(nn.Conv2d(FEATURES, FEATURES, 3, padding=1), g), nn.ReLU(),
            ortho(nn.Conv2d(FEATURES, FEATURES, 3, padding=1), g), nn.ReLU())

    def forward(self, x):
        k, cells = self.belief_channels, x.shape[-1] * x.shape[-2]
        return self.conv(torch.cat([torch.log1p(cells * x[:, :k]), x[:, k:]], dim=1))


def _pool(f):
    """[mean, max] over the map of feature maps (B, F, H, W) -> (B, 2F)."""
    return torch.cat([f.mean((-2, -1)), f.amax((-2, -1))], dim=-1)


class SizeFreeActor(nn.Module):
    """Shared ID-free actor for any grid and team size. Input (B, n, C, H, W), output (B, n, 9).

    Head input: the features at the drone's own cell (inner product of the feature maps with its
    position one-hot), and the mean and max over the map."""

    def __init__(self) -> None:
        super().__init__()
        self.trunk = SizeFreeTrunk(ACTOR_CHANNELS)
        self.mlp = nn.Sequential(ortho(nn.Linear(3 * FEATURES, HIDDEN), math.sqrt(2)), nn.ReLU())
        self.head = ortho(nn.Linear(HIDDEN, ACTIONS), 0.01)

    def forward(self, obs):
        b, n = obs.shape[:2]
        x = obs.flatten(0, 1)
        f = self.trunk(x)
        own = (f * x[:, POSITION_CHANNEL:POSITION_CHANNEL + 1]).sum((-2, -1))
        return self.head(self.mlp(torch.cat([own, _pool(f)], -1))).view(b, n, ACTIONS)


class SizeFreeCritic(nn.Module):
    """V(s) on the pooled critic state (B, POOLED_CRITIC_CHANNELS, H, W) for any grid size."""

    per_drone = False

    def __init__(self) -> None:
        super().__init__()
        self.trunk = SizeFreeTrunk(POOLED_CRITIC_CHANNELS, belief_channels=POOLED_BELIEF_CHANNELS)
        self.mlp = nn.Sequential(ortho(nn.Linear(2 * FEATURES, HIDDEN), math.sqrt(2)), nn.ReLU())
        self.head = ortho(nn.Linear(HIDDEN, 1), 1.0)

    def forward(self, state):
        return self.head(self.mlp(_pool(self.trunk(state)))).squeeze(-1)
