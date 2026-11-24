"""PettingZoo API compliance and scenario generation."""
import numpy as np
from pettingzoo.test import parallel_api_test

from sim.constants import DRONES, HORIZON
from sim.env_pz import SearchParallelEnv
from sim.scenario import make_scenario


def test_parallel_api():
    parallel_api_test(SearchParallelEnv(), num_cycles=300)


def test_seeded_reset_is_deterministic_and_in_the_training_range():
    a, b = SearchParallelEnv(), SearchParallelEnv()
    obs_a, _ = a.reset(seed=3)
    obs_b, _ = b.reset(seed=3)
    for agent in a.possible_agents:
        assert np.array_equal(obs_a[agent], obs_b[agent])
    assert 10_000_000 <= int(a._core.ids[0]) < 20_000_000


def test_time_limit_is_truncation_not_termination():
    env = SearchParallelEnv(radio="off")
    env.reset(seed=1)
    env._core.scenario.detectors[:] = 0.99
    for _ in range(HORIZON):
        _, _, term, trunc, _ = env.step({a: 0 for a in env.possible_agents})
    assert not any(term.values()) and all(trunc.values()) and env.agents == []


def test_scenario_preserves_the_documented_rng_order():
    seed = 10_000_005
    s = make_scenario([seed])
    rng = np.random.default_rng(seed)
    report = rng.uniform([11, 14], [31, 30])
    target0 = np.clip(report + rng.normal(0, 6.8, 2), 2, 40)
    drift = rng.uniform(-0.095, 0.095, 2)
    estimated = drift + rng.normal(0, 0.04, 2)
    detectors = rng.random((HORIZON, DRONES))
    assert np.array_equal(s.report[0], report)
    assert np.array_equal(s.target0[0], target0)
    assert np.array_equal(s.drift[0], drift)
    assert np.array_equal(s.estimated_drift[0], estimated)
    assert np.array_equal(s.detectors[:, 0], detectors)
