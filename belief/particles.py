"""Particle beliefs per mission, with one weight vector per viewer (guide section 6).

Viewer 0 is `global` (all scans at exact positions; training-time only, never shown to an
actor). Viewer 1 + i is drone i: its own scans at exact positions plus the records delivered
to it, which carry only a cell index. Trajectories are deterministic given the particle's
initial position and drift, so a miss can be applied at its own time stamp at any later step.

All viewers start from the same prior draw. Resampling is done per viewer, on that viewer's
weights and with its own random stream, so a drone's belief can never depend on scans it has
not received (provisional OQ-10: a resampling shared by all viewers would leak them).

Private reports (difficulty `private`, EXP-007). There is no public report; drone i holds its
own report r_i = x0 + N(0, sigma^2 I). The prior over x0 is the law of the generator's target
position before any report, clip(U(REPORT_LOW, REPORT_HIGH) + N(0, sigma^2 I), 2, 40), and
every report a viewer holds is one likelihood factor N(r_j; x0, sigma^2 I): the global viewer
holds all three from the start, drone i its own, and a report delivered later multiplies drone
i's weights once (`apply_reports`). Each viewer draws its own particles by importance sampling
from a clipped normal fitted to its reports (`private_proposal`); the weight is
prior x likelihood / proposal, in closed form per coordinate (`private_log_weight`), including
the point masses the clip puts on the boundary lines. A viewer's draw uses only its own reports.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import log_ndtr, ndtr, ndtri

from sim.arena import arena
from sim.constants import (CENTERS, DETECTION_PROBABILITY, DIFFICULTIES, DRONES, HORIZON,
                           REPORT_HIGH, REPORT_LOW, SIZE)
from sim.team import check

DRIFT_LIMIT = 0.095
DRIFT_SIGMA = 0.04
GLOBAL = 0
VIEWERS = 1 + DRONES    # viewers of the default 3-drone team; instances use `self.viewers`
_MISS_LOG = math.log(1.0 - DETECTION_PROBABILITY)
X0_LOW, X0_HIGH = 2.0, 40.0   # clip bounds of the initial target position (scenario)
PRIVATE_STREAM = 906          # particle draws of the private variant, one stream per viewer


def _phi_integral(z):
    """Antiderivative of the standard normal CDF: z Phi(z) + phi(z)."""
    return z * ndtr(z) + np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)


def _log_normal(x, mean, scale):
    return -(x - mean) ** 2 / (2 * scale ** 2) - np.log(scale * math.sqrt(2 * math.pi))


def private_proposal(mean, scale, sigma, low=REPORT_LOW, high=REPORT_HIGH):
    """Proposal centre and scale per coordinate for a viewer holding k reports.

    The prior is replaced by a moment-matched normal (centre of the report box, variance
    width^2/12 + sigma^2) and combined with the likelihood N(mean, scale^2). This only sets the
    proposal; `private_log_weight` corrects it exactly. Measured initial ESS about 0.99 N.
    """
    centre = (low + high) / 2
    prior_var = (high - low) ** 2 / 12 + sigma ** 2
    precision = 1 / prior_var + 1 / scale ** 2
    return (centre / prior_var + mean / scale ** 2) / precision, np.sqrt(1 / precision)


def private_log_weight(x, mean, scale, sigma, centre, spread, low=REPORT_LOW, high=REPORT_HIGH,
                       x0_low=X0_LOW, x0_high=X0_HIGH):
    """Log importance weight (up to a constant) of x0 ~ clip(centre + N(0, spread^2), 2, 40).

    Target: prior clip(U(a, b) + N(0, sigma^2), 2, 40), a = REPORT_LOW, b = REPORT_HIGH, times
    the reports' likelihood, which is proportional to N(x; mean, scale^2) (mean of k reports,
    scale = sigma / sqrt(k)). Per coordinate: inside (2, 40) the prior density is
    (Phi((x - a)/sigma) - Phi((x - b)/sigma)) / (b - a) and the proposal density is
    N(x; centre, spread^2). At a clip bound c both have a point mass: the prior's is
    P_c = (1/(b - a)) * integral over u in (a, b) of Phi(+-(c - u)/sigma), the proposal's
    Phi(+-(c - centre)/spread). `x` is (..., 2); returns (...). Other map sizes (EXP-012) pass
    their report box and clip bounds.
    """
    x = np.asarray(x, float)
    a, b = low, high
    X0_LOW, X0_HIGH = x0_low, x0_high
    width = b - a
    inside = (np.log(ndtr((x - a) / sigma) - ndtr((x - b) / sigma)) - np.log(width)
              + _log_normal(x, mean, scale) - _log_normal(x, centre, spread))
    mass_low = np.log(sigma / width * (_phi_integral((X0_LOW - a) / sigma)
                                       - _phi_integral((X0_LOW - b) / sigma)))
    mass_high = np.log(sigma / width * (_phi_integral((b - X0_HIGH) / sigma)
                                        - _phi_integral((a - X0_HIGH) / sigma)))
    low = (mass_low + _log_normal(X0_LOW, mean, scale)
           - log_ndtr((X0_LOW - centre) / spread))
    high = (mass_high + _log_normal(X0_HIGH, mean, scale)
            - log_ndtr((centre - X0_HIGH) / spread))
    out = np.where(x <= X0_LOW, low, np.where(x >= X0_HIGH, high, inside))
    return out.sum(-1)


def _drift_draw(estimate, u, drift_sampling):
    """Drifts from uniforms `u`: truncated-normal posterior, or the uniform prior."""
    if drift_sampling == "posterior":
        # Truncated normal: the prior times the drift-estimate likelihood, exactly.
        low = ndtr((-DRIFT_LIMIT - estimate) / DRIFT_SIGMA)
        high = ndtr((DRIFT_LIMIT - estimate) / DRIFT_SIGMA)
        return np.clip(estimate + DRIFT_SIGMA * ndtri(low + u * (high - low)),
                       -DRIFT_LIMIT, DRIFT_LIMIT)
    return -DRIFT_LIMIT + 2 * DRIFT_LIMIT * u


@dataclass
class ResampleEvent:
    """One resampling of one viewer's particle set."""

    mission: int
    viewer: int
    t: int
    ess: float  # ESS before resampling


class ParticleBelief:
    """Particle beliefs for M missions.

    Parameters are public mission data only (`report`, `estimated_drift`, `seeds`): the seeds
    only drive the particle draws, which are independent of the mission's own random stream.

    `drift_sampling="posterior"` (default) draws drifts from prior x estimate likelihood;
    `"prior"` draws them uniformly and weights by the likelihood (guide 6.1 literally). Both
    represent the same distribution, but the second starts with a low ESS (OQ-13).

    Difficulty `private`: pass `report=None` and `reports` (M, drones, 2), the private
    reports (module docstring). `from_env` picks the right inputs for a VecSearch.

    `drones` (scalable teams): the team size, so there are 1 + drones viewers. Viewer v's random
    streams are keyed by v, so the viewers of the original three drones draw exactly as before.
    """

    def __init__(self, report, estimated_drift, seeds, n: int = 2048, device="cpu",
                 dtype=torch.float32, resample: bool = True, ess_fraction: float = 0.25,
                 jitter_x: float = 0.3, jitter_d: float = 0.005,
                 drift_sampling: str = "posterior", difficulty: str = "standard",
                 reports=None, drones: int = DRONES, size: int = SIZE) -> None:
        self.m, self.n = len(seeds), n
        self.drones = check(drones if reports is None else np.shape(reports)[1])
        if reports is not None and drones != self.drones:
            raise ValueError(f"reports are for {self.drones} drones, but drones={drones}")
        self.viewers = 1 + self.drones
        # EXP-012 map size (sim.arena): clip bounds, horizon and cell centres follow the map.
        self.arena = arena(size)
        self.size, self.horizon = self.arena.size, self.arena.horizon
        self._x0_low, self._x0_high = 2.0, float(self.size - 2)
        self._pos_low, self._pos_high = 1.0, float(self.size - 1)
        self._centers = CENTERS if self.arena.original else self.arena.centers
        self.device, self.dtype = torch.device(device), dtype
        self.resample = resample
        self.ess_fraction = ess_fraction
        self.jitter_x, self.jitter_d = jitter_x, jitter_d
        self.radius = DIFFICULTIES[difficulty].radius
        sigma = DIFFICULTIES[difficulty].report_sigma
        self.sigma = sigma
        self.private = DIFFICULTIES[difficulty].private
        if self.private != (reports is not None):
            raise ValueError("`reports` is required for difficulty 'private', and only there")
        self.resample_log: list[ResampleEvent] = []
        self._rngs = [[np.random.default_rng(np.random.SeedSequence([int(s), 905, 1 + v]))
                       for v in range(self.viewers)] for s in seeds]
        estimate = np.asarray(estimated_drift, float)
        # (mission, receiver, source, stamp): records already applied.
        self._seen = torch.zeros((self.m, self.drones, self.drones, self.horizon + 1),
                                 dtype=torch.bool)
        if self.private:
            self._init_private(np.asarray(reports, float), estimate, seeds, drift_sampling)
            return
        report = np.asarray(report, float)
        x0 = np.empty((self.m, n, 2))
        d = np.empty((self.m, n, 2))
        for i, s in enumerate(seeds):
            rng = np.random.default_rng(np.random.SeedSequence([int(s), 905, 0]))
            x0[i] = np.clip(report[i] + rng.normal(0, sigma, (n, 2)), self._x0_low, self._x0_high)
            u = rng.uniform(size=(n, 2))
            d[i] = _drift_draw(estimate[i], u, drift_sampling)
        if drift_sampling == "posterior":
            logw = np.zeros((self.m, n))
        else:
            logw = -((estimate[:, None] - d) ** 2).sum(-1) / (2 * DRIFT_SIGMA ** 2)

        def per_viewer(a):
            return self._tensor(a)[:, None].repeat(1, self.viewers, *([1] * (a.ndim - 1)))

        self.x0, self.d = per_viewer(x0), per_viewer(d)      # (M, viewers, N, 2)
        self.logw = per_viewer(logw)                         # (M, viewers, N)
        self.logw -= torch.logsumexp(self.logw, -1, keepdim=True)

    def _init_private(self, reports, estimate, seeds, drift_sampling) -> None:
        """Per-viewer importance draws given the reports each viewer holds (EXP-007)."""
        m, n = self.m, self.n
        x0, d = np.empty((m, self.viewers, n, 2)), np.empty((m, self.viewers, n, 2))
        logw = np.empty((m, self.viewers, n))
        for i, s in enumerate(seeds):
            for v in range(self.viewers):
                held = reports[i] if v == GLOBAL else reports[i, v - 1:v]
                mean, scale = held.mean(0), self.sigma / math.sqrt(len(held))
                box = ({} if self.arena.original else
                       {"low": self.arena.report_low, "high": self.arena.report_high})
                bounds = ({} if self.arena.original else
                          {"x0_low": self._x0_low, "x0_high": self._x0_high})
                centre, spread = private_proposal(mean, scale, self.sigma, **box)
                rng = np.random.default_rng(np.random.SeedSequence([int(s), PRIVATE_STREAM, v]))
                x0[i, v] = np.clip(centre + spread * rng.normal(size=(n, 2)), self._x0_low,
                                   self._x0_high)
                logw[i, v] = private_log_weight(x0[i, v], mean, scale, self.sigma, centre,
                                                spread, **box, **bounds)
                d[i, v] = _drift_draw(estimate[i], rng.uniform(size=(n, 2)), drift_sampling)
        if drift_sampling != "posterior":
            logw += -((estimate[:, None, None] - d) ** 2).sum(-1) / (2 * DRIFT_SIGMA ** 2)
        self.x0, self.d, self.logw = self._tensor(x0), self._tensor(d), self._tensor(logw)
        self.logw -= torch.logsumexp(self.logw, -1, keepdim=True)
        self.reports = self._tensor(reports)                                 # (M, drones, 2)
        # (mission, receiver, source): reports held; each drone holds its own from the start.
        self._report_seen = torch.eye(self.drones, dtype=torch.bool).repeat(m, 1, 1)

    @classmethod
    def from_env(cls, env, seeds=None, **kw) -> "ParticleBelief":
        """Belief for a VecSearch's missions: the public report, or the private reports."""
        seeds = env.ids if seeds is None else seeds
        name = env.difficulty.belief       # the assumed model (differs only in mismatch variants)
        drones = getattr(env, "drones", DRONES)
        kw.setdefault("size", getattr(env, "size", SIZE))
        if env.private:
            return cls(None, env.estimated_drift, seeds, difficulty=name,
                       reports=env.scenario.private_reports, drones=drones, **kw)
        return cls(env.report, env.estimated_drift, seeds, difficulty=name, drones=drones, **kw)

    def _tensor(self, a) -> torch.Tensor:
        # Copies, so read-only NumPy views are safe.
        return torch.tensor(np.array(a), dtype=self.dtype, device=self.device)

    # ---- trajectories and weights -------------------------------------------------
    def positions(self, t) -> torch.Tensor:
        """Particle positions after t steps, (M, viewers, N, 2); same rule as the target."""
        return torch.clamp(self.x0 + self.d * t, self._pos_low, self._pos_high)

    def weights(self) -> torch.Tensor:
        """Normalized weights (M, viewers, N)."""
        return torch.exp(self.logw)

    def ess(self) -> torch.Tensor:
        """Effective sample size per mission and viewer, (M, viewers)."""
        return 1.0 / (self.weights() ** 2).sum(-1)

    # ---- updates ------------------------------------------------------------------
    def apply_misses(self, mission, viewer, xy, stamp) -> None:
        """Apply missed scans: event e is (mission, viewer, position, time stamp).

        Weights are renormalized after the update. Events of one (mission, viewer) commute.
        """
        if len(mission) == 0:
            return
        mission = torch.as_tensor(np.asarray(mission), dtype=torch.long, device=self.device)
        viewer = torch.as_tensor(np.asarray(viewer), dtype=torch.long, device=self.device)
        xy, stamp = self._tensor(np.asarray(xy)), self._tensor(np.asarray(stamp))
        rows = mission * self.viewers + viewer
        x0 = self.x0.view(-1, self.n, 2)
        d = self.d.view(-1, self.n, 2)
        logw = self.logw.view(-1, self.n)
        # Chunks bound the memory of the (events, particles, 2) tensor.
        for part in torch.arange(len(rows), device=self.device).split(4096):
            pos = torch.clamp(x0[rows[part]] + d[rows[part]] * stamp[part, None, None],
                              self._pos_low, self._pos_high)
            hit = ((pos - xy[part, None]) ** 2).sum(-1) <= self.radius ** 2
            logw.index_add_(0, rows[part], hit.to(self.dtype) * _MISS_LOG)
        touched = torch.unique(rows)
        logw[touched] -= torch.logsumexp(logw[touched], -1, keepdim=True)

    def update(self, info, t: int, resample: bool = True) -> None:
        """Process one environment step in which every scan missed.

        `resample=False` (G3 credit) defers resampling, so the caller can read the weights
        right after this step's updates and then call `resample_if_needed(t)` itself.
        """
        rows, drones = np.nonzero(info["scans"])
        if rows.size:
            xy = info["positions"][rows, drones, :2]
            stamp = np.full(rows.size, t)
            self.apply_misses(rows, np.zeros_like(rows), xy, stamp)          # global
            self.apply_misses(rows, 1 + drones, xy, stamp)                   # own scans
        self.apply_records(info["delivered"])
        if "delivered_reports" in info:
            self.apply_reports(info["delivered_reports"])
        if self.resample and resample:
            self.resample_if_needed(t)

    def apply_records(self, delivered) -> None:
        """Apply delivered records once each, at the cell centre and the record's stamp."""
        if len(delivered.stamp) == 0:
            return
        key = tuple(torch.as_tensor(np.asarray(k)) for k in
                    (delivered.mission, delivered.dst, delivered.src, delivered.stamp))
        k = self.drones
        flat = ((key[0] * k + key[1]) * k + key[2]) * (self.horizon + 1) + key[3]
        # A record listed twice in one call is also applied only once.
        _, first = np.unique(flat.numpy(), return_index=True)
        keep = np.zeros(len(flat), bool)
        keep[first] = True
        keep &= ~self._seen[key].numpy()
        if not keep.any():
            return
        self._seen[tuple(k[torch.as_tensor(keep)] for k in key)] = True
        self.apply_misses(np.asarray(delivered.mission)[keep],
                          1 + np.asarray(delivered.dst)[keep],
                          self._centers[np.asarray(delivered.cell)[keep]],
                          np.asarray(delivered.stamp)[keep])

    def apply_reports(self, delivered) -> None:
        """Private variant: multiply each receiver's weights by N(r_src; x0, sigma^2 I), once.

        `delivered` has `mission`, `dst`, `src`. A report already held (its own, delivered
        before, or listed twice) is ignored. Only viewer 1 + dst changes.
        """
        if len(delivered.mission) == 0:
            return
        if not self.private:
            raise ValueError("reports are delivered only in the private variant")
        key = tuple(torch.as_tensor(np.asarray(k), dtype=torch.long)
                    for k in (delivered.mission, delivered.dst, delivered.src))
        flat = ((key[0] * self.drones + key[1]) * self.drones + key[2]).numpy()
        _, first = np.unique(flat, return_index=True)
        keep = np.zeros(len(flat), bool)
        keep[first] = True
        keep &= ~self._report_seen[key].numpy()
        if not keep.any():
            return
        mission, dst, src = (k[torch.as_tensor(keep)] for k in key)
        self._report_seen[mission, dst, src] = True
        mission, dst, src = (k.to(self.device) for k in (mission, dst, src))
        rows = mission * self.viewers + 1 + dst
        x0 = self.x0.view(-1, self.n, 2)
        logw = self.logw.view(-1, self.n)
        report = self.reports[mission, src]                                  # (events, 2)
        loglik = -((x0[rows] - report[:, None]) ** 2).sum(-1) / (2 * self.sigma ** 2)
        logw.index_add_(0, rows, loglik)
        touched = torch.unique(rows)
        logw[touched] -= torch.logsumexp(logw[touched], -1, keepdim=True)

    def detection_probability(self, scans, positions, t, viewer: int = GLOBAL) -> torch.Tensor:
        """Probability that at least one drone detects in step t, before the miss update.

        Uses the product formula, so overlapping footprints are handled exactly.
        `scans` is (M, drones) bool and `positions` (M, drones, 2 or 3).
        """
        z = self._tensor(np.asarray(positions)[..., :2])
        scan = torch.as_tensor(np.asarray(scans), device=self.device)
        pos = torch.clamp(self.x0[:, viewer] + self.d[:, viewer] * t, self._pos_low,
                          self._pos_high)
        d2 = ((pos[:, None] - z[:, :, None]) ** 2).sum(-1)                       # (M, drones, N)
        hit = (d2 <= self.radius ** 2) & scan[:, :, None]
        miss = torch.where(hit, 1.0 - DETECTION_PROBABILITY, 1.0).prod(dim=1)    # (M, N)
        return (self.weights()[:, viewer] * (1.0 - miss)).sum(-1)

    # ---- resampling ---------------------------------------------------------------
    def resample_if_needed(self, t: int) -> None:
        """Systematically resample every viewer whose ESS is below the threshold."""
        ess = self.ess()
        for i, v in torch.nonzero(ess < self.ess_fraction * self.n).tolist():
            self.resample_log.append(ResampleEvent(i, v, t, float(ess[i, v])))
            rng = self._rngs[i][v]
            u = torch.as_tensor((np.arange(self.n) + rng.random()) / self.n)
            cumulative = torch.cumsum(torch.exp(self.logw[i, v]).double(), 0).cpu()
            idx = torch.searchsorted(cumulative / cumulative[-1], u).clamp(max=self.n - 1)
            idx = idx.to(self.device)
            x0 = self.x0[i, v][idx] + self._tensor(rng.normal(0, self.jitter_x, (self.n, 2)))
            d = self.d[i, v][idx] + self._tensor(rng.normal(0, self.jitter_d, (self.n, 2)))
            # Roughening stays inside the prior's support.
            self.x0[i, v] = torch.clamp(x0, self._x0_low, self._x0_high)
            self.d[i, v] = torch.clamp(d, -DRIFT_LIMIT, DRIFT_LIMIT)
            self.logw[i, v] = -math.log(self.n)
