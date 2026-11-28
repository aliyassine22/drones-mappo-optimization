"""Reward terms beyond the environment reward (baseline B6; later G1 to G3)."""
from __future__ import annotations

import torch


def entropy_potential(global_grid: torch.Tensor) -> torch.Tensor:
    """Phi = -H(b*) of the global belief grid, (..., 14, 14) -> (...), in nats."""
    p = global_grid.flatten(-2)
    return torch.where(p > 0, p * torch.log(p.clamp_min(1e-30)), torch.zeros_like(p)).sum(-1)


def shaping(phi, phi_next, done, gamma: float, mask_terminal: bool) -> torch.Tensor:
    """Potential-based shaping F = gamma Phi(s') - Phi(s).

    With `mask_terminal` the potential after the end of a mission is zero, which is the
    condition under which shaping leaves the optimal policy unchanged (OQ-8).
    """
    if mask_terminal:
        phi_next = phi_next * (1.0 - done)
    return gamma * phi_next - phi


def expected_detection_terms(q, crash, mask, gamma: float, cost: float) -> dict:
    """G1 reward, discount and survival weight per step (guide 8), all (T, M).

    q:     detection probability of step t (0 on crash steps and where nobody scans).
    crash: 1 where the mission crashed at step t; mask: 1 where step t was taken.

        reward_t   = q_t - c          (crash: -c - 1)
        discount_t = gamma (1 - q_t)
        survival_t = prod_{k<t} (1 - q_k)   (survival_0 = 1)

    Masked steps get reward 0; their discount and survival are never used (GAE masks them).
    """
    q = q * mask
    reward = (q - cost - crash) * mask
    discount = gamma * (1.0 - q)
    miss = torch.cat([torch.ones_like(q[:1]), 1.0 - q[:-1]])
    survival = torch.cumprod(miss, 0)
    return {"reward": reward, "discount": discount, "survival": survival}
