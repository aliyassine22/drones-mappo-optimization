"""Scripted baselines B1 and B2 (audit section 1.6; behaviour unchanged).

Scalable teams (D-021): both use sectors of width SIZE / drones, which is the original 14 m for
three drones, so any team size works and the 3-drone behaviour is unchanged. Map size (EXP-012):
the map's cells and side replace the 42 m constants; Sweep's rows run every 5 m from y = 8 m to
size - 4 m (8 ... 38 m on the original map).
"""
from __future__ import annotations

import numpy as np

from sim.constants import CENTERS, DIRECTIONS, DRONES, SCAN, SIZE


def steer(position: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Scan when within 1.85 m of the goal, otherwise move in the closest direction."""
    vec = goal - position
    direction = (vec @ DIRECTIONS[:8].T).argmax(-1)
    return np.where(np.linalg.norm(vec, axis=-1) < 1.85, SCAN, direction)


def greedy(env, radio: bool) -> np.ndarray:
    """Coordinated greedy (`radio=False`) or radio-aware greedy (`radio=True`), B2.

    Private variant (EXP-007): each drone's forecast uses its own report, plus, for the
    radio-aware variant only, the reports delivered to it (`env.forecast_view`).
    """
    ar = getattr(env, "arena", None)
    centers, size = (CENTERS, SIZE) if ar is None or ar.original else (ar.centers, ar.size)
    pos = env.flight.pos[..., :2]
    distance = np.linalg.norm(centers - pos[..., None, :], axis=-1)
    forecast = env.forecast_view(received=radio)                             # (N, drones, 2)
    variance = 8.5 ** 2 + 0.11 * env.t
    prior = np.exp(-np.sum((centers - forecast[:, :, None]) ** 2, -1) / (2 * variance))
    fresh = np.where(env.own > 0, np.exp(-(env.t + 1 - env.own) / 17), 0)
    if radio:
        heard = np.where(env.remote > 0, np.exp(-(env.t + 1 - env.remote) / 17), 0)
        fresh = np.maximum(fresh, heard)
    # Favour the preassigned sector without forbidding useful handoffs.
    k = getattr(env, "drones", DRONES)
    sector = np.minimum((centers[:, 0] / (size / k)).astype(int), k - 1)
    priority = np.where(sector == np.arange(k)[:, None], 1, 0.47 if radio else 0)
    score = prior * (1 - 0.93 * fresh) * priority / (1 + 0.075 * distance)
    return steer(pos, centers[score.argmax(-1)])


class Sweep:
    """Sector sweep (lawnmower), B1. Stateful: one route index per drone and mission.

    Drone a sweeps the sector [a w, (a + 1) w) with w = SIZE / drones, on three lanes at
    3/14, 8/14 and 12/14 of the sector width (3, 8 and 12 m for the original 14 m sectors).
    The route is built on the first call, when the team size is known.
    """

    def __init__(self, n: int) -> None:
        self.n = n
        self.next = self.route = None

    @staticmethod
    def make_route(drones: int, size: int = SIZE) -> np.ndarray:
        width = size / drones
        lanes = np.array([3, 8, 12]) * (width / 14)
        rows = (8, 13, 18, 23, 28, 33, 38) if size == SIZE else tuple(range(8, size - 3, 5))
        return np.array([[(x + width * a, y)
                          for iy, y in enumerate(rows)
                          for x in (lanes if iy % 2 == 0 else lanes[::-1])]
                         for a in range(drones)])

    def __call__(self, env) -> np.ndarray:
        k = getattr(env, "drones", DRONES)
        if self.route is None:
            self.route = self.make_route(k, getattr(env, "size", SIZE))
            self.next = np.zeros((self.n, k), int)
        goals = self.route[np.arange(k), self.next]
        actions = steer(env.flight.pos[..., :2], goals)
        self.next = (self.next + (actions == SCAN)) % self.route.shape[1]
        return actions
