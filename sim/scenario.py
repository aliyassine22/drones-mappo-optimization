"""Mission generation. The RNG call order is part of the spec (audit section 1.3)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.constants import DRONES, HORIZON, REPORT_SIGMA, SIZE


@dataclass
class Scenario:
    """Pre-drawn quantities of N missions. Target, drift and detectors are privileged."""

    report: np.ndarray            # (N, 2) noisy reported position (public)
    target0: np.ndarray           # (N, 2) true initial position
    drift: np.ndarray             # (N, 2) true drift per environment step
    estimated_drift: np.ndarray   # (N, 2) noisy drift estimate (public)
    detectors: np.ndarray         # (HORIZON, N, DRONES) detector uniforms

    def target(self, t: int) -> np.ndarray:
        """True target position after t steps."""
        return np.clip(self.target0 + self.drift * t, 1.0, SIZE - 1.0)

    def forecast(self, t: int) -> np.ndarray:
        """Public forecast after t steps (its clip bounds differ from the target's)."""
        return np.clip(self.report + self.estimated_drift * t, 0, SIZE)


def make_scenario(ids, report_sigma: float = REPORT_SIGMA, drift_scale: float = 1.0) -> Scenario:
    """Draw one mission per seed, preserving the old repository's call order."""
    n = len(ids)
    report, target0 = np.empty((n, 2)), np.empty((n, 2))
    drift, estimated = np.empty((n, 2)), np.empty((n, 2))
    detectors = np.empty((HORIZON, n, DRONES))
    for i, seed in enumerate(ids):
        rng = np.random.default_rng(int(seed))
        report[i] = rng.uniform([11, 14], [31, 30])
        target0[i] = np.clip(report[i] + rng.normal(0, report_sigma, 2), 2, SIZE - 2)
        # drift_scale != 1 only in model-mismatch variants; same RNG calls either way.
        drift[i] = rng.uniform(-0.095 * drift_scale, 0.095 * drift_scale, 2)
        estimated[i] = drift[i] + rng.normal(0, 0.04, 2)
        detectors[:, i] = rng.random((HORIZON, DRONES))
    return Scenario(report, target0, drift, estimated, detectors)
