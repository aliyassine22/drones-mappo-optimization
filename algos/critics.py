"""Networks: shared actor, centralized critic, local critic (IPPO), counterfactual Q."""
from __future__ import annotations

import math

import torch
from torch import nn

from belief.render import ACTOR_CHANNELS, CELLS, CRITIC_CHANNELS
from sim.constants import DRONES, GRID

ACTIONS = 9
HIDDEN = 128


def ortho(layer, gain: float):
    """Orthogonal weights and zero bias."""
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class Trunk(nn.Module):
    """Three 3x3 conv layers of 32 channels and a 128-unit layer; extra features are appended.

    The first `belief_channels` channels are probability grids: one cell holds about 0.005,
    against 1.0 in the other channels, so without rescaling the network hardly sees them. They
    enter as log1p(CELLS * p), which is 0.69 for a uniform belief and stays bounded (OQ-17).
    """

    def __init__(self, channels: int, extra: int = 0, belief_channels: int = 1) -> None:
        super().__init__()
        self.belief_channels = belief_channels
        g = math.sqrt(2)
        self.conv = nn.Sequential(
            ortho(nn.Conv2d(channels, 32, 3, padding=1), g), nn.ReLU(),
            ortho(nn.Conv2d(32, 32, 3, padding=1), g), nn.ReLU(),
            ortho(nn.Conv2d(32, 32, 3, padding=1), g), nn.ReLU(), nn.Flatten())
        self.mlp = nn.Sequential(ortho(nn.Linear(32 * GRID * GRID + extra, HIDDEN), g), nn.ReLU())

    def forward(self, x, extra=None):
        k = self.belief_channels
        x = torch.cat([torch.log1p(CELLS * x[:, :k]), x[:, k:]], dim=1)
        z = self.conv(x)
        if extra is not None:
            z = torch.cat([z, extra], dim=-1)
        return self.mlp(z)


def drone_ids(like: torch.Tensor, shape) -> torch.Tensor:
    """One-hot drone IDs for a batch of shape (..., DRONES)."""
    return torch.eye(DRONES, dtype=like.dtype, device=like.device).expand(*shape, DRONES, DRONES)


class Actor(nn.Module):
    """Shared actor. Input (B, DRONES, C, 14, 14), output logits (B, DRONES, 9)."""

    def __init__(self) -> None:
        super().__init__()
        self.trunk = Trunk(ACTOR_CHANNELS, extra=DRONES)
        self.head = ortho(nn.Linear(HIDDEN, ACTIONS), 0.01)

    def forward(self, obs):
        b = obs.shape[0]
        ids = drone_ids(obs, (b,)).reshape(b * DRONES, DRONES)
        z = self.trunk(obs.flatten(0, 1), ids)
        return self.head(z).view(b, DRONES, ACTIONS)


class ActorComm(Actor):
    """G3 (EXP-017): the shared actor with a second head, silent/send, on the same trunk.

    Output (B, DRONES, 9 + 2): move/scan logits, then silent/send logits. Inputs are unchanged
    (local observation and drone ID only).
    """

    def __init__(self) -> None:
        super().__init__()
        self.comm = ortho(nn.Linear(HIDDEN, 2), 0.01)

    def forward(self, obs):
        b = obs.shape[0]
        ids = drone_ids(obs, (b,)).reshape(b * DRONES, DRONES)
        z = self.trunk(obs.flatten(0, 1), ids)
        return torch.cat([self.head(z), self.comm(z)], -1).view(b, DRONES, ACTIONS + 2)


def action_dist(logits, actions=None):
    """(log_prob of `actions`, entropy) for move logits (..., 9) or move+comm logits (..., 11).

    With a comm head, actions are (..., 2) and both are sums over the two independent heads.
    `actions=None` returns (sampled actions, their log_prob).
    """
    if logits.shape[-1] == ACTIONS:
        dist = torch.distributions.Categorical(logits=logits)
        if actions is None:
            a = dist.sample()
            return a, dist.log_prob(a)
        return dist.log_prob(actions), dist.entropy()
    move = torch.distributions.Categorical(logits=logits[..., :ACTIONS])
    comm = torch.distributions.Categorical(logits=logits[..., ACTIONS:])
    if actions is None:
        a = torch.stack([move.sample(), comm.sample()], -1)
        return a, move.log_prob(a[..., 0]) + comm.log_prob(a[..., 1])
    return (move.log_prob(actions[..., 0]) + comm.log_prob(actions[..., 1]),
            move.entropy() + comm.entropy())


class CentralCritic(nn.Module):
    """V(s) on the critic state (B, C, 14, 14); one value per mission, shared by the drones."""

    per_drone = False

    def __init__(self) -> None:
        super().__init__()
        self.trunk = Trunk(CRITIC_CHANNELS, belief_channels=1 + DRONES)
        self.head = ortho(nn.Linear(HIDDEN, 1), 1.0)

    def forward(self, state):
        return self.head(self.trunk(state)).squeeze(-1)


class CentralCriticID(nn.Module):
    """V(s, i) (G2, D-015): one shared head on the critic state plus a one-hot drone ID.

    The convolutional trunk runs once per state; the ID is appended before the 128-unit layer,
    exactly as Trunk appends extra features. Returns (B, DRONES).
    """

    per_drone = True

    def __init__(self) -> None:
        super().__init__()
        self.trunk = Trunk(CRITIC_CHANNELS, extra=DRONES, belief_channels=1 + DRONES)
        self.head = ortho(nn.Linear(HIDDEN, 1), 1.0)

    def forward(self, state):
        b, k = state.shape[0], self.trunk.belief_channels
        x = torch.cat([torch.log1p(CELLS * state[:, :k]), state[:, k:]], dim=1)
        z = self.trunk.conv(x)                                            # (B, F)
        z = z[:, None].expand(b, DRONES, z.shape[-1])
        ids = drone_ids(state, (b,))                                      # (B, DRONES, DRONES)
        h = self.trunk.mlp(torch.cat([z, ids], -1).flatten(0, 1))
        return self.head(h).view(b, DRONES)


class LocalCritic(nn.Module):
    """V(o_i) on the local observation of each drone (IPPO); returns (B, DRONES)."""

    per_drone = True

    def __init__(self) -> None:
        super().__init__()
        self.trunk = Trunk(ACTOR_CHANNELS, extra=DRONES)
        self.head = ortho(nn.Linear(HIDDEN, 1), 1.0)

    def forward(self, obs):
        b = obs.shape[0]
        ids = drone_ids(obs, (b,)).reshape(b * DRONES, DRONES)
        return self.head(self.trunk(obs.flatten(0, 1), ids)).view(b, DRONES)


class CounterfactualQ(nn.Module):
    """Q(s, a_-i, .) for each drone: (B, DRONES, 9) given the state and the other actions."""

    def __init__(self) -> None:
        super().__init__()
        self.trunk = Trunk(CRITIC_CHANNELS, extra=DRONES + (DRONES - 1) * ACTIONS,
                           belief_channels=1 + DRONES)
        self.head = ortho(nn.Linear(HIDDEN, ACTIONS), 1.0)

    def forward(self, state, actions):
        b = state.shape[0]
        onehot = torch.nn.functional.one_hot(actions, ACTIONS).to(state.dtype)   # (B, D, 9)
        rows = []
        for i in range(DRONES):
            others = [onehot[:, j] for j in range(DRONES) if j != i]
            ident = torch.zeros(b, DRONES, dtype=state.dtype, device=state.device)
            ident[:, i] = 1.0
            rows.append(self.head(self.trunk(state, torch.cat([ident, *others], -1))))
        return torch.stack(rows, 1)
