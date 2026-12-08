"""Mission generation. The RNG call order is part of the spec (audit section 1.3)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.arena import arena
from sim.constants import DRONES, REPORT_SIGMA, SIZE
from sim.team import EXTRA_DETECTOR_STREAM, EXTRA_REPORT_KEY, check

PRIVATE_STREAM = 702  # SeedSequence key of the private reports (701 is the radio trace)


@dataclass
class Scenario:
    """Pre-drawn quantities of N missions. Target, drift and detectors are privileged."""

    report: np.ndarray            # (N, 2) noisy reported position (public)
    target0: np.ndarray           # (N, 2) true initial position
    drift: np.ndarray             # (N, 2) true drift per environment step
    estimated_drift: np.ndarray   # (N, 2) noisy drift estimate (public)
    detectors: np.ndarray         # (HORIZON, N, drones) detector uniforms
    # Private variant only (EXP-007). `report` is then all NaN: there is no public report.
    private_reports: np.ndarray | None = None  # (N, drones, 2) drone i's own report
    anchor: np.ndarray | None = None           # (N, 2) the standard report draw (privileged)
    size: int = SIZE                           # map side (EXP-012); 42 = the original map

    def target(self, t: int) -> np.ndarray:
        """True target position after t steps."""
        return np.clip(self.target0 + self.drift * t, 1.0, self.size - 1.0)

    def forecast(self, t: int) -> np.ndarray:
        """Public forecast after t steps (its clip bounds differ from the target's)."""
        return np.clip(self.report + self.estimated_drift * t, 0, self.size)


def make_scenario(ids, report_sigma: float = REPORT_SIGMA, drift_scale: float = 1.0,
                  private: bool = False, drones: int = DRONES, size: int = SIZE) -> Scenario:
    """Draw one mission per seed, preserving the old repository's call order.

    `drift_scale != 1` only in model-mismatch variants (EXP-006); same RNG calls either way.
    `private=True` (EXP-007): the draws above are unchanged (same target, drift, estimate and
    detectors as the standard mission), but the report is withheld (kept as the privileged
    `anchor`) and each drone i gets r_i = target0 + N(0, sigma^2 I) from a separate stream, so
    the reports are independent given target0.

    `drones` (scalable teams, sim.team): the original 3-drone draws are made exactly as before
    and drone i keeps its column in every team size; drones 3+ draw their detector uniforms
    from SeedSequence([seed, 703]) and their private reports from SeedSequence([seed, 702, 1]).
    A smaller team uses the first `drones` columns.

    `size` (EXP-012, sim.arena): the same calls in the same order, with the report box scaled
    to the map, the clips at the map's edges and `arena(size).horizon` detector draws per drone.
    """
    drones = check(drones)
    ar = arena(size)
    horizon = ar.horizon
    low, high = ([11, 14], [31, 30]) if ar.original else (ar.report_low, ar.report_high)
    n = len(ids)
    report, target0 = np.empty((n, 2)), np.empty((n, 2))
    drift, estimated = np.empty((n, 2)), np.empty((n, 2))
    detectors = np.empty((horizon, n, max(drones, DRONES)))
    for i, seed in enumerate(ids):
        rng = np.random.default_rng(int(seed))
        report[i] = rng.uniform(low, high)
        target0[i] = np.clip(report[i] + rng.normal(0, report_sigma, 2), 2, ar.size - 2)
        # drift_scale != 1 only in model-mismatch variants; same RNG calls either way.
        drift[i] = rng.uniform(-0.095 * drift_scale, 0.095 * drift_scale, 2)
        estimated[i] = drift[i] + rng.normal(0, 0.04, 2)
        detectors[:, i, :DRONES] = rng.random((horizon, DRONES))
        if drones > DRONES:
            extra = np.random.default_rng(np.random.SeedSequence([int(seed), EXTRA_DETECTOR_STREAM]))
            # Drone-major draw (one drone's 100 values after another), so teams stay nested.
            detectors[:, i, DRONES:] = extra.random((drones - DRONES, horizon)).T
    detectors = detectors[:, :, :drones]
    if not private:
        return Scenario(report, target0, drift, estimated, detectors, size=ar.size)
    reports = np.empty((n, max(drones, DRONES), 2))
    for i, seed in enumerate(ids):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), PRIVATE_STREAM]))
        reports[i, :DRONES] = target0[i] + rng.normal(0, report_sigma, (DRONES, 2))
        if drones > DRONES:
            extra = np.random.default_rng(np.random.SeedSequence(
                [int(seed), PRIVATE_STREAM, EXTRA_REPORT_KEY]))
            reports[i, DRONES:] = target0[i] + extra.normal(0, report_sigma, (drones - DRONES, 2))
    reports = reports[:, :drones]
    return Scenario(np.full_like(report, np.nan), target0, drift, estimated, detectors,
                    private_reports=reports, anchor=report, size=ar.size)
