"""Generalized advantage estimation with a state-dependent discount."""
from __future__ import annotations

import torch


def gae(rewards, values, discounts, done, lam: float, mask=None):
    """Advantages and returns for one reward stream.

    rewards, discounts, done: (T, ...); `values`: (T + 1, ...), the last row being the value
    after the final step. `done[t]` is 1 where the mission ended at step t (detection, crash
    or the 100-step limit), so nothing is bootstrapped past it. `mask[t]` is 1 where the step
    was actually taken; masked steps get advantage 0 and do not leak into earlier ones.

        delta_t = r_t + discount_t (1 - done_t) V_{t+1} - V_t
        A_t     = delta_t + discount_t lam (1 - done_t) A_{t+1}
        R_t     = A_t + V_t
    """
    T = rewards.shape[0]
    cont = 1.0 - done.to(values.dtype)
    if mask is None:
        mask = torch.ones_like(cont)
    mask = mask.to(values.dtype)
    advantages = torch.zeros_like(rewards)
    future = torch.zeros_like(rewards[0])
    for t in range(T - 1, -1, -1):
        delta = rewards[t] + discounts[t] * cont[t] * values[t + 1] - values[t]
        future = (delta + discounts[t] * lam * cont[t] * future) * mask[t]
        advantages[t] = future
    return advantages, advantages + values[:T]
