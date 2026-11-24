"""Observation values against the environment state (Gate 2 QA follow-up).

The decentralization tests check what may not reach an observation; these check that what
does reach it is right, for every mission and drone, including the received records.
"""
import numpy as np
import pytest

from sim.constants import (COST, DRONES, GRID, HORIZON, LINKS, RADIOS, RING, SCAN, SIZE, SPEED,
                           cell_index)
from sim.env_core import VecSearch
from sim.env_pz import SearchParallelEnv

IDS = [10_000_040, 10_000_041, 10_000_042, 10_000_043, 10_000_044]


def actions_for(rng, n):
    scan = rng.random((n, DRONES)) < 0.5
    return np.where(scan, SCAN, rng.integers(0, 8, (n, DRONES)))


class ReferenceRadio:
    """Independent per-record model of the channel, one mission at a time (plain loops)."""

    def __init__(self, trace):
        self.trace = trace  # (HORIZON, links)
        self.rings = [[] for _ in range(DRONES)]
        self.last = {link: 0 for link in LINKS}

    def step(self, t, scans):
        """`scans`: {drone: cell}. Returns the set of (dst, src, cell, stamp) newly received."""
        for drone, cell in scans.items():
            self.rings[drone] = (self.rings[drone] + [(t, cell)])[-RING:]
        new = set()
        for k, (src, dst) in enumerate(LINKS):
            if self.trace[t - 1, k]:
                continue
            for stamp, cell in self.rings[src]:
                if stamp > self.last[(src, dst)]:
                    new.add((dst, src, cell, stamp))
            if self.rings[src]:
                self.last[(src, dst)] = max(self.last[(src, dst)],
                                            max(s for s, _ in self.rings[src]))
        return new


def test_observation_values_match_state_and_received_rows_match_reference():
    env = VecSearch(IDS, list(RADIOS), event_radio=True)
    env.scenario.detectors[:] = 0.99
    scenario = env.scenario
    refs = [ReferenceRadio(env.channel.trace[:, m]) for m in range(env.n)]
    own = np.zeros((env.n, DRONES, GRID * GRID), int)
    remote = np.zeros_like(own)
    rng = np.random.default_rng(2)
    for t in range(1, 41):
        acts = actions_for(rng, env.n)
        obs, _, _, _ = env.step(acts)
        pos = env.flight.pos[..., :2]
        rows = set()
        for m in range(env.n):
            cells = cell_index(pos[m])
            scans = {d: int(cells[d]) for d in range(DRONES) if acts[m, d] == SCAN}
            for d, c in scans.items():
                own[m, d, c] = t
            for dst, src, cell, stamp in refs[m].step(t, scans):
                rows.add((m, dst, src, cell, stamp))
                remote[m, dst, cell] = max(remote[m, dst, cell], stamp)
        r = obs["received"]
        got = list(zip(r["mission"].tolist(), r["drone"].tolist(), r["source"].tolist(),
                       r["cell"].tolist(), r["stamp"].tolist()))
        assert len(got) == len(set(got)) and set(got) == rows
        assert np.array_equal(obs["pos"], pos) and np.array_equal(obs["vel"], env.flight.vel[..., :2])
        assert np.array_equal(obs["own"], own) and np.array_equal(obs["remote"], remote)
        assert (obs["t"] == t).all()
        for d in range(DRONES):
            assert np.array_equal(obs["report"][:, d], scenario.report)
            assert np.array_equal(obs["estimated_drift"][:, d], scenario.estimated_drift)
    assert env.active.all() and remote.any() and own.any()


def test_wrapper_vector_contains_exactly_the_agents_quantities():
    env = SearchParallelEnv(radio="scattered")
    env.reset(seed=5)
    env._core.scenario.detectors[:] = 0.99
    rng = np.random.default_rng(6)
    for _ in range(15):
        obs, _, _, _, info = env.step({a: SCAN if rng.random() < 0.5 else int(rng.integers(0, 8))
                                       for a in env.possible_agents})
        assert all(v == {} for v in info.values())  # nothing privileged in agent infos
    core = env._core
    for i, agent in enumerate(env.possible_agents):
        expected = np.concatenate([
            core.flight.pos[0, i, :2] / SIZE, core.flight.vel[0, i, :2] / SPEED,
            core.scenario.report[0] / SIZE, core.scenario.estimated_drift[0], [core.t / HORIZON],
            core.own[0, i] / HORIZON, core.channel.remote[0, i] / HORIZON]).astype(np.float32)
        assert np.array_equal(obs[agent], expected)


def test_detection_at_the_last_step_is_termination():
    env = SearchParallelEnv(radio="off")
    env.reset(seed=1)
    core = env._core
    core.scenario.detectors[:] = 0.99
    core.scenario.target0[:] = core.flight.pos[0, 0, :2]
    core.scenario.drift[:] = 0
    core.scenario.detectors[HORIZON - 1] = 0.0
    for _ in range(HORIZON):
        _, reward, term, trunc, _ = env.step({a: SCAN for a in env.possible_agents})
    assert all(term.values()) and not any(trunc.values()) and set(term) == set(env.possible_agents)
    assert all(r == pytest.approx(1 - COST) for r in reward.values())


def test_info_fields_match_their_definitions():
    """Beliefs and later critics read `info`; a finished mission must not produce scans."""
    env = VecSearch(IDS, list(RADIOS))
    env.scenario.detectors[:] = 0.99
    env.scenario.target0[0] = env.flight.pos[0, 0, :2]
    env.scenario.drift[0] = 0
    env.scenario.detectors[4, 0] = 0.0  # mission 0 is found in step 5 if drone 0 scans
    rng = np.random.default_rng(3)
    for t in range(1, 20):
        acts = actions_for(rng, env.n)
        acts[0, 0] = SCAN
        before_active = env.active.copy()
        _, _, done, info = env.step(acts)
        assert np.array_equal(info["running"], before_active)
        assert np.array_equal(info["scans"], (acts == SCAN) & before_active[:, None])
        assert np.array_equal(info["positions"], env.flight.pos)
        assert np.array_equal(info["target"], env.scenario.target(t))
        for k, (src, dst) in enumerate(LINKS):
            assert np.array_equal(info["link_up"][:, src, dst], ~env.channel.trace[t - 1, :, k])
        assert np.array_equal(done, ~env.active)
    assert env.found[0] and not env.active[0]
    assert not info["scans"][0].any()


def test_observation_and_received_key_sets_are_exact():
    """Extra keys (for example link states or the target) would be a leak path."""
    env = VecSearch(IDS, list(RADIOS), event_radio=True)
    base = {"pos", "vel", "own", "remote", "report", "estimated_drift", "t"}
    assert set(env.observe()) == base | {"received"}
    assert set(env.observe()["received"]) == {"mission", "drone", "source", "cell", "stamp"}
    assert set(VecSearch(IDS, list(RADIOS)).observe()) == base


def test_wrapper_passes_actions_in_agent_order_and_uses_its_radio():
    env = SearchParallelEnv(radio="off")
    env.reset(seed=2)
    core = env._core
    assert core.radios == ["off"]
    seen = []
    step = core.step
    core.step = lambda a: (seen.append(np.array(a)), step(a))[1]
    env.step({"drone_0": 1, "drone_1": 4, "drone_2": 7})
    assert seen[0].tolist() == [[1, 4, 7]]


def test_wrapper_reset_infos_are_empty_and_there_is_no_state_method():
    env = SearchParallelEnv(radio="scattered")
    _, infos = env.reset(seed=3)
    assert infos == {a: {} for a in env.possible_agents}
    with pytest.raises((NotImplementedError, AttributeError)):
        env.state()


def test_info_detection_crash_and_delivered_match_their_definitions():
    env = VecSearch(IDS, list(RADIOS))
    env.scenario.detectors[:] = 0.99
    env.scenario.target0[0] = env.flight.pos[0, 0, :2]
    env.scenario.drift[0] = 0
    env.scenario.detectors[0, 0] = 0.0
    env.flight.pos[1, 0, 2] = -5.0
    _, _, _, info = env.step(np.full((env.n, DRONES), SCAN))
    assert info["detected"].tolist() == [True, False, False, False, False]
    assert info["crash"].tolist() == [False, True, False, False, False]
    d = info["delivered"]
    assert (d.stamp == 1).all() and (d.src != d.dst).all()
    assert all(not env.channel.trace[0, m, LINKS.index((s, r))]
               for m, s, r in zip(d.mission, d.src, d.dst))
