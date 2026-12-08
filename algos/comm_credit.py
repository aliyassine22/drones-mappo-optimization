"""G3 communication credit (guide section 8, EXP-017): the counterfactual value of each message.

For each message delivered from drone i to drone j in step t, the credit compares j's policy on
the observation it will act on at t + 1 (o_j) with the same observation without that message
(o'_j). Each policy is scored by U*(a, j), the expected detection mass under the GLOBAL belief at
the position j would occupy after action a:

    C_i,t = sum_{j != i} 1[delivered] (sum_a pi(a|o_j) U*(a,j) - sum_a pi(a|o'_j) U*(a,j))
            - byte_cost * bytes_i,t

o'_j is exact: every belief update adds a term to the receiver's log-weights, so the terms added
by i's packet (the records first delivered from i to j at step t, and i's report if it was
first delivered then) are subtracted again before renormalising. This needs the weights after
the step's updates and before any resampling (`ParticleBelief.update(..., resample=False)`).

Training-time only: U* uses the global belief, which actors never receive.
"""
from __future__ import annotations

import numpy as np
import torch

from belief.particles import _MISS_LOG, GLOBAL, VIEWERS
from belief.render import CELLS, actor_obs, grids
from sim.constants import CELL, CENTERS, DETECTION_PROBABILITY, DIRECTIONS, DRONES, GRID, SIZE, SPEED

# Commanded displacement of one 0.5 s step (the measured steady step is about 1.6 m).
STEP_METRES = SPEED * 0.5
MOVES = len(DIRECTIONS)


def utilities(belief, positions, t: int) -> torch.Tensor:
    """U*(a, j) of every drone and move/scan action: (M, DRONES, 9).

    `positions` (M, DRONES, 2+) are the drones' positions after step t; particles are moved to
    t + 1, the step in which the action would be taken.
    """
    kw = {"dtype": belief.dtype, "device": belief.device}
    xy = torch.as_tensor(np.asarray(positions)[..., :2], **kw)
    step = torch.as_tensor(DIRECTIONS * STEP_METRES, **kw)
    targets = torch.clamp(xy[:, :, None] + step, 0.0, float(SIZE))            # (M, D, 9, 2)
    w = belief.weights()[:, GLOBAL]                                           # (M, N)
    pos = belief.positions(t + 1)[:, GLOBAL]                                  # (M, N, 2)
    out = []
    for i in range(DRONES):  # bounds the (M, 9, N) distance tensor
        d2 = ((pos[:, None] - targets[:, i, :, None]) ** 2).sum(-1)           # (M, 9, N)
        out.append((w[:, None] * (d2 <= belief.radius ** 2)).sum(-1))
    return DETECTION_PROBABILITY * torch.stack(out, 1)


def message_deltas(belief, info):
    """Log-weight terms that each delivered packet added to its receiver this step.

    Returns (mission, src, dst) as LongTensors of shape (P,), one entry per pair with new
    content, and `delta` (P, N): the sum of the miss terms of the records first delivered from
    src to dst, plus the report likelihood if src's report was first delivered to dst.
    """
    d = info["delivered"]
    parts = [(np.asarray(d.mission), np.asarray(d.src), np.asarray(d.dst))]
    rep = info.get("delivered_reports")
    if rep is not None:
        parts.append((np.asarray(rep.mission), np.asarray(rep.src), np.asarray(rep.dst)))
    m_all = np.concatenate([p[0] for p in parts]).astype(np.int64)
    if len(m_all) == 0:
        empty = torch.empty(0, dtype=torch.long, device=belief.device)
        return empty, empty, empty, torch.empty((0, belief.n), dtype=belief.dtype,
                                                device=belief.device)
    s_all = np.concatenate([p[1] for p in parts]).astype(np.int64)
    j_all = np.concatenate([p[2] for p in parts]).astype(np.int64)
    key = (m_all * DRONES + s_all) * DRONES + j_all
    uniq, inverse = np.unique(key, return_inverse=True)
    dev = belief.device
    delta = torch.zeros((len(uniq), belief.n), dtype=belief.dtype, device=dev)
    x0 = belief.x0.view(-1, belief.n, 2)
    dd = belief.d.view(-1, belief.n, 2)
    n_rec = len(d.mission)
    if n_rec:
        idx = torch.as_tensor(inverse[:n_rec], dtype=torch.long, device=dev)
        rows = torch.as_tensor(m_all[:n_rec] * VIEWERS + 1 + j_all[:n_rec], device=dev)
        centre = torch.as_tensor(CENTERS[np.asarray(d.cell)], dtype=belief.dtype, device=dev)
        stamp = torch.as_tensor(np.asarray(d.stamp), dtype=belief.dtype, device=dev)
        for part in torch.arange(n_rec, device=dev).split(4096):
            r = rows[part]
            pos = torch.clamp(x0[r] + dd[r] * stamp[part, None, None], 1.0, 41.0)
            hit = ((pos - centre[part, None]) ** 2).sum(-1) <= belief.radius ** 2
            delta.index_add_(0, idx[part], hit.to(belief.dtype) * _MISS_LOG)
    if len(m_all) > n_rec:
        sl = slice(n_rec, None)
        idx = torch.as_tensor(inverse[sl], dtype=torch.long, device=dev)
        rows = torch.as_tensor(m_all[sl] * VIEWERS + 1 + j_all[sl], device=dev)
        report = belief.reports[torch.as_tensor(m_all[sl], device=dev),
                                torch.as_tensor(s_all[sl], device=dev)]
        loglik = -((x0[rows] - report[:, None]) ** 2).sum(-1) / (2 * belief.sigma ** 2)
        delta.index_add_(0, idx, loglik)
    m = torch.as_tensor(uniq // (DRONES * DRONES), device=dev)
    src = torch.as_tensor((uniq // DRONES) % DRONES, device=dev)
    dst = torch.as_tensor(uniq % DRONES, device=dev)
    return m, src, dst, delta


def viewer_grids(belief, mission, viewer, logw, t: int) -> torch.Tensor:
    """Grids (P, 14, 14) of given log-weights on the particles of (mission, viewer) rows."""
    w = torch.softmax(logw, -1)
    pos = belief.positions(t)[mission, viewer]                                # (P, N, 2)
    cell = torch.clamp((pos / CELL).long(), 0, GRID - 1)
    index = cell[..., 0] + GRID * cell[..., 1]
    out = torch.zeros((len(mission), CELLS), dtype=belief.dtype, device=belief.device)
    out.scatter_add_(1, index, w)
    return out.view(-1, GRID, GRID)


def move_probs(actor, x, chunk: int) -> torch.Tensor:
    """Move/scan probabilities (B, DRONES, 9) of an actor (with or without a comm head)."""
    out = [actor(x[i:i + chunk])[..., :MOVES] for i in range(0, len(x), chunk)]
    return torch.softmax(torch.cat(out), -1)


@torch.no_grad()
def communication_credit(actor, belief, info, obs_next, t: int, byte_cost: float,
                         chunk: int = 1024) -> tuple:
    """C_i,t of every drone, (M, DRONES), and the delivery gain part alone (before the byte cost).

    Call after `belief.update(info, t, resample=False)` and before resampling.
    """
    m, src, dst, delta = message_deltas(belief, info)
    gain = torch.zeros((belief.m, DRONES), dtype=belief.dtype, device=belief.device)
    if len(m):
        g = grids(belief, t)
        a_obs = actor_obs(obs_next, belief, g)                               # (M, D, C, 14, 14)
        u = utilities(belief, info["positions"], t)                          # (M, D, 9)
        logw = belief.logw[m, 1 + dst] - delta
        cf = a_obs[m].clone()
        rows = torch.arange(len(m), device=belief.device)
        cf[rows, dst, 0] = viewer_grids(belief, m, 1 + dst, logw, t)
        p_with = move_probs(actor, a_obs, chunk)[m, dst]                      # (P, 9)
        p_without = move_probs(actor, cf, chunk)[rows, dst]
        value = ((p_with - p_without) * u[m, dst]).sum(-1)
        gain.index_put_((m, src), value, accumulate=True)
    cost = torch.as_tensor(info["bytes_attempted"], dtype=belief.dtype, device=belief.device)
    return gain - byte_cost * cost, gain
