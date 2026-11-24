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
