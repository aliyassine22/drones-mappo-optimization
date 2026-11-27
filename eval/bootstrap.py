"""Mission-clustered paired bootstrap (guide 9.4) and the direction-aware claim rule.

A mission is the cluster: its results under the five radio conditions are averaged first, so
the five conditions of one mission are never treated as independent samples. Differences are
always `a - b` (method minus reference); `better` says which sign is an improvement.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DIRECTIONS = ("lower", "higher")


@dataclass
class Interval:
    mean: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0

    def improves(self, better: str) -> bool:
        """The whole interval lies on the improving side of zero."""
        _check(better)
        return self.high < 0 if better == "lower" else self.low > 0


def _check(better: str) -> None:
    if better not in DIRECTIONS:
        raise ValueError(f"better must be 'lower' or 'higher', got {better!r}")


def mission_means(values: np.ndarray) -> np.ndarray:
    """(..., radios, missions) -> per-mission mean over radio conditions."""
    return np.asarray(values, float).mean(axis=-2)


def _interval(point: float, means: np.ndarray, level: float) -> Interval:
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return Interval(float(point), float(low), float(high))


def paired_difference(a: np.ndarray, b: np.ndarray, resamples: int = 10_000, seed: int = 0,
                      level: float = 0.95) -> Interval:
    """Bootstrap interval of mean(a - b) over missions; a and b are (radios, missions).

    The same resampled missions are used for both, so the comparison stays paired.
    """
    diff = mission_means(a) - mission_means(b)
    n = len(diff)
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for start in range(0, resamples, 500):
        idx = rng.integers(0, n, (min(500, resamples - start), n))
        means[start:start + len(idx)] = diff[idx].mean(axis=1)
    return _interval(diff.mean(), means, level)


def two_level_difference(a: np.ndarray, b: np.ndarray, resamples: int = 10_000, seed: int = 0,
                         level: float = 0.95) -> Interval:
    """Two-level bootstrap interval of mean(a) - mean(b): seeds, then missions as clusters.

    `a` is (seeds, radios, missions); `b` is the same (its own seeds) or (radios, missions) for a
    deterministic reference. Each resample draws the seeds of each method independently with
    replacement (training seeds of different methods are not paired), then one set of missions
    shared by both methods (paired). Radios are averaged first.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.ndim != 3 or b.ndim not in (2, 3):
        raise ValueError("a must be (seeds, radios, missions), b the same or (radios, missions)")
    if a.shape[1:] != b.shape[-2:]:
        raise ValueError(f"radio/mission shapes differ: {a.shape[1:]} vs {b.shape[-2:]}")
    ma = mission_means(a)                               # (seeds_a, missions)
    mb = mission_means(b if b.ndim == 3 else b[None])   # (seeds_b, missions)
    sa, sb, n = len(ma), len(mb), ma.shape[1]
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for start in range(0, resamples, 200):
        k = min(200, resamples - start)
        da = ma[rng.integers(0, sa, (k, sa))].mean(axis=1)    # (k, missions)
        db = mb[rng.integers(0, sb, (k, sb))].mean(axis=1)
        idx = rng.integers(0, n, (k, n))
        means[start:start + k] = np.take_along_axis(da - db, idx, axis=1).mean(axis=1)
    return _interval(ma.mean() - mb.mean(), means, level)


def seeds_agreeing(seed_values: np.ndarray, baseline: np.ndarray, better: str) -> tuple:
    """(number of seeds whose mean difference is strictly on the improving side, seeds).

    `seed_values` is (seeds, radios, missions); `baseline` is (radios, missions) or
    (seeds_b, radios, missions), in which case it is averaged over its seeds (seed indices of
    different methods are not paired).
    """
    _check(better)
    base = np.asarray(baseline, float)
    base = base.mean(axis=0) if base.ndim == 3 else base
    per_seed = np.array([(mission_means(s) - mission_means(base)).mean()
                         for s in np.asarray(seed_values, float)])
    good = per_seed < 0 if better == "lower" else per_seed > 0
    return int(good.sum()), len(per_seed)


def claim_supported(interval: Interval, agreeing: int, seeds: int, better: str) -> bool:
    """Gain claim: the interval lies on the improving side and >= 80% of seeds agree there.

    `agreeing` must come from `seeds_agreeing` with the same `better`.
    """
    return interval.improves(better) and agreeing >= np.ceil(0.8 * seeds)
