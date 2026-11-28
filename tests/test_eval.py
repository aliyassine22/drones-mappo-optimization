"""Evaluation loops, the hard variant, the duplicate-scan metric and the bootstrap."""
import numpy as np
import pytest
import torch

from baselines import cem_policies as cem
from baselines.scripted import Sweep
from belief.particles import ParticleBelief
from eval.bootstrap import (Interval, claim_supported, paired_difference, seeds_agreeing)
from eval.run_matrix import duplicate_scans, run, run_crossed
from sim.constants import DIFFICULTIES, RADIOS, SCAN
from sim.env_core import VecSearch
from sim.scenario import make_scenario


# ---- hard variant ----------------------------------------------------------------------
def test_standard_variant_is_unchanged_by_the_difficulty_setting():
    ids = [10_970_000, 10_970_001]
    a, b = VecSearch(ids, ["reliable"] * 2), VecSearch(ids, ["reliable"] * 2, difficulty="standard")
    assert np.array_equal(a.scenario.target0, b.scenario.target0)
    assert a.difficulty.radius == 3.4 and a.difficulty.report_sigma == 6.8


def test_hard_variant_noise_radius_and_rng_order():
    ids = [10_970_010]
    s, h = make_scenario(ids), make_scenario(ids, 9.0)
    assert np.array_equal(s.report, h.report)  # same report draw
    # The noise draw has the same underlying normals, scaled by 9.0 / 6.8 (before clipping).
    raw = np.random.default_rng(ids[0])
    report = raw.uniform([11, 14], [31, 30])
    expected = np.clip(report + raw.normal(0, 9.0, 2), 2, 40)
    assert np.array_equal(h.target0[0], expected)
    e = VecSearch(ids, ["reliable"], difficulty="hard")
    e.scenario.detectors[:] = 0.0
    for offset, hit in ((2.39, True), (2.41, False)):
        e.reset()
        e.scenario.detectors[:] = 0.0
        e.scenario.drift[:] = 0
        e.scenario.target0[:] = e.flight.pos[0, 0, :2] + (0.0, offset)
        e.step(np.array([[SCAN, 0, 0]]))
        assert bool(e.found[0]) is hit


def test_hard_belief_uses_the_hard_radius_and_noise():
    report, est = np.array([[21.0, 22.0]]), np.zeros((1, 2))
    std = ParticleBelief(report, est, [1], n=20_000, dtype=torch.float64)
    hard = ParticleBelief(report, est, [1], n=20_000, dtype=torch.float64, difficulty="hard")
    assert float(hard.x0[0, 0].std()) > 1.2 * float(std.x0[0, 0].std())
    z = np.array([[21.0, 22.0]])
    for b, radius in ((std, 3.4), (hard, 2.4)):
        before = b.weights()[0, 0].clone()
        inside = ((b.positions(0)[0, 0] - torch.as_tensor(z[0])) ** 2).sum(-1) <= radius ** 2
        b.apply_misses([0], [0], z, [0])
        ratio = b.weights()[0, 0] / before
        assert float(ratio[inside].max() / ratio[~inside].min()) == pytest.approx(0.25, rel=1e-9)
    assert DIFFICULTIES["hard"].radius == 2.4 and DIFFICULTIES["hard"].report_sigma == 9.0


def test_cem_policies_use_the_environments_scan_radius():
    """The miss-likelihood policy models the sensor; on the hard task it must use 2.4 m."""
    ids = [10_970_020, 10_970_021]
    seen = []
    for difficulty in ("standard", "hard"):
        env = VecSearch(ids, ["reliable"] * 2, difficulty=difficulty)
        pol = cem.miss_likelihood(2)
        acts = []
        for _ in range(60):
            acts.append(pol(env))
            env.step(acts[-1])
        seen.append(np.stack(acts))
    assert not np.array_equal(seen[0], seen[1])


# ---- metrics ---------------------------------------------------------------------------
def test_duplicate_scan_rate_counts_teammates_only():
    # columns: mission, step, x, y, drone
    base = [(0, 5, 10.0, 10.0, 0)]
    cases = [([(0, 5, 12.0, 10.0, 1)], 2),             # same step, 2 m apart: both count
             ([(0, 15, 12.0, 10.0, 1)], 1),            # 10 steps later: the later one counts
             ([(0, 16, 12.0, 10.0, 1)], 0),            # 11 steps: too late
             ([(0, 8, 14.0, 10.0, 1)], 0),             # 4 m away
             ([(0, 8, 10.0, 10.0, 0)], 0),             # own repeat is not a duplicate
             ([(1, 5, 10.0, 10.0, 1)], 0)]             # another mission
    for extra, expected in cases:
        rows = np.array(base + extra, float)
        assert duplicate_scans(rows, 2)[0] == expected, extra
    assert duplicate_scans(np.empty((0, 5)), 1)[0] == 0


def test_run_reports_every_field_and_crossed_runs_share_missions():
    ids = np.arange(10_970_100, 10_970_106)
    out = run_crossed(ids, Sweep, batch=3)
    assert set(out) == set(RADIOS)
    for radio, o in out.items():
        assert np.array_equal(o.ids, ids) and o.radios == [radio] * 6
        assert (o.time >= 1).all() and (o.time <= 100).all()
        assert o.capped_seconds.max() <= 50
        assert (o.time[~o.found] == 100).all()
    assert out["off"].sent.sum() == 0 and out["reliable"].sent.sum() > 0


def test_run_batches_equal_one_batch():
    ids = np.arange(10_970_200, 10_970_208)
    whole = run(ids, ["scattered"] * 8, Sweep)
    part = run(ids[3:5], ["scattered"] * 2, Sweep)
    assert np.array_equal(whole.time[3:5], part.time)
    assert np.array_equal(whole.duplicate_scans[3:5], part.duplicate_scans)


# ---- bootstrap -------------------------------------------------------------------------
def test_paired_bootstrap_interval_covers_and_detects():
    rng = np.random.default_rng(0)
    base = rng.normal(20, 5, (5, 300))
    noise = rng.normal(0, 1, (5, 300))
    shifted = base + noise - 1.0                           # a true difference of -1 s
    i = paired_difference(shifted, base, resamples=2000)
    assert i.excludes_zero and i.low < -1.0 < i.high + 0.2 and abs(i.mean + 1.0) < 0.15
    none = paired_difference(base + noise, base, resamples=2000)
    assert not none.excludes_zero or abs(none.mean) < 0.2


def test_bootstrap_clusters_by_mission():
    """Conditions of a mission are averaged first: repeating them must not narrow the interval."""
    rng = np.random.default_rng(1)
    d = rng.normal(0, 3, (1, 200))
    once = paired_difference(d, np.zeros_like(d), resamples=3000)
    five = paired_difference(np.repeat(d, 5, axis=0), np.zeros((5, 200)), resamples=3000)
    assert (five.high - five.low) == pytest.approx(once.high - once.low, rel=1e-9)
    # Independent conditions do narrow it.
    ind = paired_difference(rng.normal(0, 3, (5, 200)), np.zeros((5, 200)), resamples=3000)
    assert (ind.high - ind.low) < 0.6 * (once.high - once.low)


def test_bootstrap_coverage_of_the_nominal_level():
    """Across repeated null samples the 95% interval contains zero about 95% of the time."""
    rng = np.random.default_rng(2)
    hits = sum(not paired_difference(rng.normal(0, 1, (5, 120)), np.zeros((5, 120)),
                                     resamples=400, seed=k).excludes_zero for k in range(200))
    assert 180 <= hits <= 200


def test_seed_agreement_and_claim_rule():
    base = np.zeros((5, 40))
    seeds = np.stack([np.full((5, 40), v) for v in (-2, -1, -3, 0.5, -2)])
    agree, n = seeds_agreeing(seeds, base, better="lower")
    assert (agree, n) == (4, 5)
    good = Interval(-1.5, -2.0, -1.0)
    assert claim_supported(good, 4, 5, better="lower")
    assert not claim_supported(good, 3, 5, better="lower")
    assert not claim_supported(Interval(-0.1, -0.5, 0.3), 5, 5, better="lower")


def test_claim_rule_with_four_seeds_needs_all_four():
    """D-008: with 4 seeds the 80% rule means 4 of 4 (3 of 4 = 75% must not pass)."""
    lower = Interval(-1.5, -2.0, -1.0)
    assert claim_supported(lower, 4, 4, better="lower")
    assert not claim_supported(lower, 3, 4, better="lower")
    higher = Interval(0.03, 0.01, 0.05)
    assert claim_supported(higher, 4, 4, better="higher")
    assert not claim_supported(higher, 3, 4, better="higher")
