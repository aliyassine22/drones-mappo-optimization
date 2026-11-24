"""Beliefs, q_t and rendering against plain loops, plus the prior (Gate 3 QA follow-up).

Adapted from the QA reviewer's reference tests. The loops share no code with the belief
package except the initial particle draws.
"""
import numpy as np
import pytest
import torch
from scipy import stats

from baselines.scripted import greedy
from belief.particles import ParticleBelief
from belief.render import actor_obs, critic_obs
from sim.constants import CENTERS, DRONES, RADIOS
from sim.env_core import VecSearch
from sim.scenario import make_scenario

MISS = np.log(0.25)


def test_all_viewers_q_and_rendering_against_loops():
    ids = np.arange(10_900_000, 10_900_005)
    n = 600
    env = VecSearch(ids, list(RADIOS))
    env.scenario.detectors[:] = 0.99
    b = ParticleBelief(env.report, env.estimated_drift, ids, resample=False, dtype=torch.float64, n=n)
    x0, d0 = b.x0[:, 0].numpy(), b.d[:, 0].numpy()
    lw = np.zeros((5, 1 + DRONES, n))
    last_scan = np.zeros((5, DRONES, 14, 14))
    rng = np.random.default_rng(0)

    def at(m, t):
        return np.clip(x0[m] + d0[m] * t, 1, 41)

    def hit(m, t, z):
        return np.hypot(*(at(m, t) - z).T) <= 3.4

    for t in range(1, 101):
        acts = greedy(env, True) if rng.random() < 0.7 else rng.integers(0, 9, (5, DRONES))
        _, _, _, info = env.step(acts)
        w = np.exp(lw)
        w /= w.sum(-1, keepdims=True)
        for v in range(1 + DRONES):
            q = b.detection_probability(info["scans"], info["positions"], t, v).numpy()
            for m in range(5):
                miss = np.ones(n)
                for i in range(DRONES):
                    if info["scans"][m, i]:
                        miss *= 1 - 0.75 * hit(m, t, info["positions"][m, i, :2])
                assert abs(q[m] - (w[m, v] * (1 - miss)).sum()) < 1e-12
        b.update(info, t)
        for m in range(5):
            for i in range(DRONES):
                if info["scans"][m, i]:
                    z = info["positions"][m, i, :2]
                    lw[m, 0] += hit(m, t, z) * MISS
                    lw[m, 1 + i] += hit(m, t, z) * MISS
                    c = np.clip((z / 3).astype(int), 0, 13)
                    last_scan[m, i, c[1], c[0]] = t
        got = info["delivered"]
        for m, dst, cell, stamp in zip(got.mission, got.dst, got.cell, got.stamp):
            lw[m, 1 + dst] += hit(m, stamp, CENTERS[cell]) * MISS
    w = np.exp(lw)
    w /= w.sum(-1, keepdims=True)
    np.testing.assert_allclose(b.weights().numpy(), w, atol=1e-12)
    # Rendering at the final step (t = 100, so the time plane is 1).
    actor = actor_obs(env.observe(), b).numpy()
    critic = critic_obs(env.flight.pos, 100, b).numpy()
    edges = [np.arange(0, 43, 3)] * 2
    for m in range(5):
        g = np.stack([np.histogram2d(at(m, 100)[:, 1], at(m, 100)[:, 0], bins=edges,
                                     weights=w[m, v])[0] for v in range(1 + DRONES)])
        p = np.zeros((DRONES, 14, 14))
        for i in range(DRONES):
            c = np.clip((env.flight.pos[m, i, :2] / 3).astype(int), 0, 13)
            p[i, c[1], c[0]] = 1
        recency = np.where(last_scan[m] > 0, np.exp(-(100 - last_scan[m]) / 17), 0)
        one = np.ones_like(p)
        np.testing.assert_allclose(actor[m], np.stack([g[1:], p, recency, one], 1), atol=1e-6)
        np.testing.assert_allclose(critic[m], np.concatenate([g, p, one[:1]]), atol=1e-6)
    assert last_scan.any() and not np.allclose(actor[0], actor[1])


@pytest.mark.parametrize("report, estimate", [((12.0, 29.0), (0.09, -0.03)),
                                              ((30.0, 15.0), (-0.16, 0.2))])
def test_prior_marginals(report, estimate):
    b = ParticleBelief(np.array([report]), np.array([estimate]), [5], n=100_000, dtype=torch.float64)
    for k in range(2):
        r, e = report[k], estimate[k]
        d = b.d[0, 0, :, k].numpy()
        x = b.x0[0, 0, :, k].numpy()
        truth = stats.truncnorm((-0.095 - e) / 0.04, (0.095 - e) / 0.04, loc=e, scale=0.04)
        assert stats.kstest(d, truth.cdf).statistic < 0.008
        assert x.min() >= 2 and x.max() <= 40
        for edge, mass in ((2, stats.norm.cdf((2 - r) / 6.8)), (40, 1 - stats.norm.cdf((40 - r) / 6.8))):
            at_edge = (x <= 2).mean() if edge == 2 else (x >= 40).mean()
            assert abs(at_edge - mass) < 0.004


def test_prior_weights_are_uniform_under_the_posterior_sampling():
    b = ParticleBelief(np.array([[20.0, 20.0]]), np.array([[0.05, 0.05]]), [5], n=1000)
    assert torch.allclose(b.weights(), torch.full_like(b.weights(), 1 / 1000))


def test_particles_do_not_come_from_the_missions_own_stream():
    """The belief seeds equal the mission seeds, so the draws must use another stream.

    Drawing from the mission stream would put the true target itself among the particles.
    """
    ids = list(range(10_900_100, 10_900_300))
    s = make_scenario(ids)
    b = ParticleBelief(s.report, s.estimated_drift, ids, n=512, dtype=torch.float64)
    inside = ((s.target0 > 2.0) & (s.target0 < 40.0)).all(1)  # not clipped, hence unique
    assert inside.sum() > 100
    x0 = b.x0[:, 0].numpy()
    closest = np.abs(x0 - s.target0[:, None]).max(-1).min(-1)
    assert closest[inside].min() > 1e-9


def test_particles_do_not_depend_on_privileged_quantities():
    """Only report, drift estimate and seed enter; the same public data give the same set."""
    ids = [10_900_400]
    s = make_scenario(ids)
    a = ParticleBelief(s.report, s.estimated_drift, ids)
    s.target0 += 3
    s.drift += 1
    b = ParticleBelief(s.report, s.estimated_drift, ids)
    assert torch.equal(a.x0, b.x0) and torch.equal(a.d, b.d) and torch.equal(a.logw, b.logw)


def test_resampling_roughens_positions_and_drifts_and_stays_in_the_prior_support():
    b = ParticleBelief(np.array([[20.0, 20.0]]), np.array([[0.0, 0.0]]), [6], n=2048, dtype=torch.float64)
    b.x0[0, 0] = 10.0
    b.d[0, 0] = 0.01
    b.logw[0, 0, 0] = 30.0
    b.logw[0, 0] -= torch.logsumexp(b.logw[0, 0], 0)
    b.resample_if_needed(10)
    assert [(e.viewer, e.t) for e in b.resample_log] == [(0, 10)]
    assert float(b.x0[0, 0].std()) == pytest.approx(0.3, rel=0.1)
    assert float(b.d[0, 0].std()) == pytest.approx(0.005, rel=0.1)
    b.x0[0, 0] = 2.0
    b.d[0, 0] = 0.095
    b.logw[0, 0, 0] = 30.0
    b.logw[0, 0] -= torch.logsumexp(b.logw[0, 0], 0)
    b.resample_if_needed(11)
    assert float(b.x0[0, 0].min()) >= 2.0 and float(b.x0[0, 0].max()) <= 40.0
    assert float(b.d[0, 0].abs().max()) <= 0.095
    # Roughening away from the edge actually happened.
    assert float(b.x0[0, 0].std()) > 0.05
