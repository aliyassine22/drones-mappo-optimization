"""Mission-clustered paired bootstrap (guide 9.4).

A mission is the cluster: its results under the five radio conditions are averaged first, so
the five conditions of one mission are never treated as independent samples.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Interval:
    mean: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


def mission_means(values: np.ndarray) -> np.ndarray:
    """(radios, missions) -> per-mission mean over radio conditions."""
    return np.asarray(values, float).mean(axis=0)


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
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return Interval(float(diff.mean()), float(low), float(high))


def seeds_agreeing(seed_values: np.ndarray, baseline: np.ndarray) -> tuple:
    """(number of seeds whose mean difference has the sign of the overall one, seeds).

    `seed_values` is (seeds, radios, missions), `baseline` (radios, missions) or the same shape.
    """
    base = baseline if baseline.ndim == 3 else np.broadcast_to(baseline, seed_values.shape)
    per_seed = np.array([(mission_means(s) - mission_means(b)).mean()
                         for s, b in zip(seed_values, base)])
    overall = np.sign(per_seed.mean())
    return int((np.sign(per_seed) == overall).sum()), len(per_seed)


def claim_supported(interval: Interval, agreeing: int, seeds: int) -> bool:
    """Gain claim: the interval excludes zero and it holds in at least 4 of 5 seeds."""
    return interval.excludes_zero and agreeing >= np.ceil(0.8 * seeds)
