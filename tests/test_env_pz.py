"""PettingZoo API compliance and scenario generation."""
import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from sim.constants import COST, DRONES, HORIZON, SCAN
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


def hold(env):
    """Every drone scans: no movement, so the mission cannot crash."""
    return {a: SCAN for a in env.possible_agents}


def quiet_env(radio="off"):
    """A started mission in which no scan detects."""
    env = SearchParallelEnv(radio=radio)
    env.reset(seed=1)
    env._core.scenario.detectors[:] = 0.99
    return env


def test_time_limit_is_truncation_not_termination():
    env = quiet_env()
    for step in range(1, HORIZON):
        _, _, term, trunc, _ = env.step(hold(env))
        assert env.agents == env.possible_agents, f"mission ended early at step {step}"
        assert not any(term.values()) and not any(trunc.values())
    _, _, term, trunc, _ = env.step(hold(env))
    assert set(term) == set(trunc) == set(env.possible_agents)
    assert not any(term.values()) and all(trunc.values()) and env.agents == []


def test_detection_is_termination_not_truncation():
    env = quiet_env()
    env._core.scenario.target0[:] = env._core.flight.pos[0, 0, :2]
    env._core.scenario.drift[:] = 0
    env._core.scenario.detectors[:] = 0.0
    _, reward, term, trunc, _ = env.step(hold(env))
    assert set(reward) == set(term) == set(env.possible_agents)
    assert all(term.values()) and not any(trunc.values())
    assert all(r == pytest.approx(1 - COST) for r in reward.values())


def test_crash_is_termination_not_truncation():
    env = quiet_env()
    env._core.flight.pos[0, 1, 2] = -5.0
    _, reward, term, trunc, _ = env.step(hold(env))
    assert set(reward) == set(term) == set(env.possible_agents)
    assert all(term.values()) and not any(trunc.values())
    assert all(r == pytest.approx(-1 - COST) for r in reward.values())


def test_running_step_reward_reaches_every_agent():
    env = quiet_env()
    _, reward, _, _, _ = env.step(hold(env))
    assert set(reward) == set(env.possible_agents)
    assert all(r == pytest.approx(-COST) for r in reward.values())


@pytest.mark.parametrize("i", range(DRONES))
def test_agent_vector_ignores_other_drones_data(i):
    """Perturb every other drone; the vector of agent i must not change."""
    env = quiet_env("scattered")
    rng = np.random.default_rng(4)
    for _ in range(20):
        obs, *_ = env.step({a: SCAN if rng.random() < 0.5 else int(rng.integers(0, 8))
                            for a in env.possible_agents})
    assert env.agents, "the mission must still be running"
    core, agent = env._core, env.possible_agents[i]
    before = obs[agent]
    assert core.own[0, i].any() and core.channel.remote[0, i].any()
    for j in range(DRONES):
        if j != i:
            core.own[0, j] += 7
            core.channel.remote[0, j] += 5
            core.flight.pos[0, j] += 3
            core.flight.vel[0, j] += 1
    assert np.array_equal(before, env._observations(core.observe())[agent])
    # Positive control: both maps of agent i reach its vector.
    core.own[0, i] += 1
    with_own = env._observations(core.observe())[agent]
    assert not np.array_equal(before, with_own)
    core.channel.remote[0, i] += 1
    assert not np.array_equal(with_own, env._observations(core.observe())[agent])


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
