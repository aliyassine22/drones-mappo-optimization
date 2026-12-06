"""Hand-written send rules for the send/silent action (EXP-013, a baseline for G3).

A rule decides, per drone and step, whether to transmit, using only what the drone knows:
- "always": send every step (equals the environment without comm_action);
- "never":  never send;
- "on_new": send at the first step (to share the drone's own report) and afterwards only when the
  drone has scanned since its last send, i.e. when it holds a scan record its teammates may lack.
"""
from __future__ import annotations

import numpy as np

from sim.constants import DRONES

RULES = ("always", "never", "on_new")


class SendRule:
    """Per-mission, per-drone send decisions for one rule; call `observe` after every step."""

    def __init__(self, n: int, rule: str) -> None:
        if rule not in RULES:
            raise ValueError(f"unknown send rule {rule!r}; known: {RULES}")
        self.rule = rule
        self.pending = np.zeros((n, DRONES), bool)
        self.started = False

    def decide(self, env) -> np.ndarray:
        n = len(self.pending)
        if self.rule == "always":
            return np.ones((n, DRONES), int)
        if self.rule == "never":
            return np.zeros((n, DRONES), int)
        send = self.pending | (not self.started)
        self.started = True
        self.pending &= ~send
        return send.astype(int)

    def observe(self, info) -> None:
        self.pending |= np.asarray(info["scans"], bool)


class WithSendRule:
    """Wrap a move/scan policy (scripted or learned) so it also returns a send bit."""

    def __init__(self, inner, n: int, rule: str) -> None:
        self.inner, self.send = inner, SendRule(n, rule)

    def __call__(self, env) -> np.ndarray:
        move = np.asarray(self.inner(env))
        return np.stack([move, self.send.decide(env)], -1)

    def update(self, env, info) -> None:
        self.send.observe(info)
        if hasattr(self.inner, "update"):
            self.inner.update(env, info)
