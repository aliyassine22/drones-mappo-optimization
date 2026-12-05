"""Particles and drone state rendered as 14 x 14 grids (guide section 6.3)."""
from __future__ import annotations

import numpy as np
import torch

from belief.particles import GLOBAL, ParticleBelief
from sim.constants import CELL, DRONES, GRID, HORIZON, cell_index

SCAN_DECAY = 17.0  # steps; the freshness constant of the old greedy baseline (OQ-11)
CELLS = GRID * GRID
# Actor: belief, own position, own scan recency, time. Teammate positions are omitted: the
# radio carries no position headers (guide 6.3 item 4, OQ-12).
ACTOR_CHANNELS = 4
# Critic: global belief, three local beliefs, three positions, time.
CRITIC_CHANNELS = 1 + DRONES + DRONES + 1


def grids(belief: ParticleBelief, t: int) -> torch.Tensor:
    """Weight histograms (M, viewers, 14, 14). Entries sum to 1 per viewer."""
    cell = torch.clamp((belief.positions(t) / CELL).long(), 0, GRID - 1)
    index = cell[..., 0] + GRID * cell[..., 1]
    v = belief.viewers
    out = torch.zeros((belief.m, v, CELLS), dtype=belief.dtype, device=belief.device)
    out.scatter_add_(2, index, belief.weights())
    return out.view(belief.m, v, GRID, GRID)


def _one_hot(xy: np.ndarray) -> np.ndarray:
    """Position one-hot grids; `xy` (..., 2) -> (..., 14, 14)."""
    flat = np.zeros((*xy.shape[:-1], CELLS), np.float32)
    np.put_along_axis(flat, cell_index(xy)[..., None], 1.0, axis=-1)
    return flat.reshape(*xy.shape[:-1], GRID, GRID)


def actor_obs(obs: dict, belief: ParticleBelief, belief_grids: torch.Tensor | None = None):
    """(M, DRONES, ACTOR_CHANNELS, 14, 14) built only from what each drone knows.

    `belief_grids` may be passed to avoid recomputing; only the viewers 1..DRONES (the
    drones' own beliefs) are used, never the global one.
    """
    t = int(obs["t"][0, 0])
    g = grids(belief, t) if belief_grids is None else belief_grids
    local = g[:, 1:]
    age = t - obs["own"].astype(np.float32)
    recency = np.where(obs["own"] > 0, np.exp(-age / SCAN_DECAY), 0).astype(np.float32)
    recency = recency.reshape(*recency.shape[:2], GRID, GRID)
    kw = {"dtype": belief.dtype, "device": belief.device}
    position = torch.as_tensor(_one_hot(obs["pos"]), **kw)
    scans = torch.as_tensor(recency, **kw)
    time = torch.full_like(position, t / HORIZON)
    return torch.stack([local, position, scans, time], dim=2)


def critic_obs(positions: np.ndarray, t: int, belief: ParticleBelief,
               belief_grids: torch.Tensor | None = None) -> torch.Tensor:
    """(M, CRITIC_CHANNELS, 14, 14): global and local beliefs, positions, time.

    Uses the global belief but never the true target. Network channels (link states, message
    ages, belief gaps) are reserved for G5 and must not be added here.
    """
    g = grids(belief, t) if belief_grids is None else belief_grids
    position = torch.as_tensor(_one_hot(np.asarray(positions)[..., :2]),
                               dtype=belief.dtype, device=belief.device)
    time = torch.full_like(position[:, :1], t / HORIZON)
    return torch.cat([g[:, [GLOBAL]], g[:, 1:], position, time], dim=1)


# Pooled critic (scalable teams, flag critic.pooled): the same information as `critic_obs`, but
# with a fixed number of channels for any team size and invariant to the order of the drones.
POOLED_CRITIC_CHANNELS = 5      # global belief, mean and max local belief, drone count, time
POOLED_BELIEF_CHANNELS = 3      # the first three are probability grids (log1p-rescaled)


def critic_obs_pooled(positions: np.ndarray, t: int, belief: ParticleBelief,
                      belief_grids: torch.Tensor | None = None) -> torch.Tensor:
    """(M, POOLED_CRITIC_CHANNELS, 14, 14): global belief, mean and max over the drones' local
    beliefs, the number of drones in each cell, and time.

    Like `critic_obs` it uses the global belief but never the true target, and no network
    channels (links, message ages, belief gaps; reserved for G5).
    """
    g = grids(belief, t) if belief_grids is None else belief_grids
    local = g[:, 1:]
    count = torch.as_tensor(_one_hot(np.asarray(positions)[..., :2]).sum(1, keepdims=True),
                            dtype=belief.dtype, device=belief.device)
    time = torch.full_like(count, t / HORIZON)
    return torch.cat([g[:, [GLOBAL]], local.mean(1, keepdim=True), local.amax(1, keepdim=True),
                      count, time], dim=1)
