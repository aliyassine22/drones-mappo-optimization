"""Evaluation loops: one policy over missions, batched, with explicit radio conditions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.constants import DRONES, RADIOS
from sim.env_core import VecSearch

STEP_SECONDS = 0.5


@dataclass
class Outcome:
    """Per-mission results. Misses and crashes are scored at 100 steps (50 s)."""

    ids: np.ndarray
    radios: list
    found: np.ndarray
    crashed: np.ndarray
    time: np.ndarray        # capped steps
    returns: np.ndarray
    duplicate: np.ndarray
    searches: np.ndarray
    coverage: np.ndarray
    sent: np.ndarray
    received: np.ndarray
    duplicate_scans: np.ndarray  # scans near a teammate's recent scan (guide G2 definition)

    @property
    def capped_seconds(self) -> np.ndarray:
        return self.time * STEP_SECONDS


def run(ids, radios, make_policy, physics: str = "fast", difficulty: str = "standard",
        drones: int = DRONES, size: int = 42, comm_action: bool = False) -> Outcome:
    """Run one fresh policy instance on one batch of missions until all have ended.

    `comm_action` (G3): the policy returns (N, DRONES, 2) actions with a send bit.
    """
    env = VecSearch(ids, radios, physics=physics, difficulty=difficulty, drones=drones, size=size,
                    comm_action=comm_action)
    scans = [np.empty((0, 5))]  # rows (mission, step, x, y, drone)
    policy = make_policy(len(ids))
    try:
        while env.active.any():
            _, _, _, info = env.step(policy(env))
            m, d = np.nonzero(info["scans"])
            scans.append(np.column_stack([m, np.full(len(m), env.t),
                                          info["positions"][m, d, :2], d]))
            if hasattr(policy, "update"):
                policy.update(env, info)
        return Outcome(np.asarray(ids), list(radios), env.found.copy(), env.crashed.copy(),
                       env.time.copy(), env.returns.copy(), env.duplicate.copy(),
                       env.searches.copy(), env.team.sum(1), env.channel.sent.copy(),
                       env.channel.received.copy(),
                       duplicate_scans(np.concatenate(scans), env.n))
    finally:
        env.close()


def concat(parts) -> Outcome:
    """Concatenate batch results."""
    fields = {k: np.concatenate([getattr(p, k) for p in parts])
              for k in Outcome.__dataclass_fields__ if k != "radios"}
    return Outcome(radios=[r for p in parts for r in p.radios], **fields)


def duplicate_scans(scans: np.ndarray, n: int, metres: float = 3.0, steps: int = 10) -> np.ndarray:
    """Scans within 3 m and 10 steps of a teammate's scan (same step included), per mission."""
    out = np.zeros(n, int)
    for m in range(n):
        s = scans[scans[:, 0] == m]
        if len(s) < 2:
            continue
        dt = s[:, None, 1] - s[None, :, 1]
        near = np.linalg.norm(s[:, None, 2:4] - s[None, :, 2:4], axis=-1) <= metres
        mate = s[:, None, 4] != s[None, :, 4]
        out[m] = ((dt >= 0) & (dt <= steps) & near & mate).any(axis=1).sum()
    return out


def run_legacy(ids, make_policy, physics: str = "bullet", batches: int = 10) -> Outcome:
    """Old literature protocol: radio `RADIOS[seed % 5]`, missions split into batches."""
    parts = []
    for group in np.array_split(np.asarray(ids), batches):
        parts.append(run(group, [RADIOS[int(i) % 5] for i in group], make_policy, physics))
    return concat(parts)


def run_crossed(ids, make_policy, physics: str = "fast", batch: int = 100,
                difficulty: str = "standard", drones: int = DRONES, size: int = 42,
                comm_action: bool = False) -> dict:
    """Every mission under all five radio conditions (guide 9.2). Returns {radio: Outcome}.

    `drones` (scalable teams): team size; the default is the original 3-drone task. `size`
    (EXP-012): map side in m; the default is the original 42 m map. `comm_action` (G3,
    EXP-017): the policy also returns a send bit.
    """
    out = {}
    for radio in RADIOS:
        parts = [run(group, [radio] * len(group), make_policy, physics, difficulty, drones, size,
                     comm_action)
                 for group in np.array_split(np.asarray(ids), max(1, len(ids) // batch))]
        out[radio] = concat(parts)
    return out
