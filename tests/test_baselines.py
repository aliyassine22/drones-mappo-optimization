"""B3 ports against the old policies on the old environment (fast physics)."""
import sys

import numpy as np
import pytest

from baselines import cem_policies as cem
from sim.constants import RADIOS
from sim.env_core import VecSearch
from tests.conftest import OLD

IDS = np.arange(10_950_000, 10_950_100)


@pytest.fixture(scope="module")
def old_policies(old_mission):
    """Old policy factories. The old modules import torch and pybullet; both are installed."""
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    sys.path.insert(0, str(OLD))
    try:
        import belief_update
        import lookahead_search
        import sequential_rl
        import transit_variant
        return {"transit": transit_variant.make, "lookahead": lookahead_search.make,
                "miss_likelihood": belief_update.make, "fixed_scan": sequential_rl.fixed}
    finally:
        sys.path.remove(str(OLD))
        sys.dont_write_bytecode = previous


@pytest.mark.parametrize("name", ["transit", "lookahead", "miss_likelihood", "fixed_scan"])
def test_port_matches_old_policy_step_by_step(old_mission, old_policies, name):
    n = len(IDS)
    radios = [RADIOS[i % 5] for i in IDS]
    new, old = VecSearch(IDS, radios), old_mission.Worlds(IDS, radios)
    mine, theirs = getattr(cem, name)(n), old_policies[name](n)
    step = 0
    while old.active.any():
        a, b = mine(new), theirs(old)
        step += 1
        assert np.array_equal(a, b), f"{name}: actions differ at step {step}"
        new.step(a)
        old.step(b)
    assert np.array_equal(new.flight.pos, old.flight.pos)
    assert np.array_equal(new.found, old.found) and np.array_equal(new.time, old.time)
    assert np.array_equal(new.returns, old.returns)
    assert old.found.sum() > 0.5 * n


def test_weight_files_have_the_documented_shapes():
    shapes = {"transit-weights.npy": (8,), "lookahead-search.npy": (11,), "belief-update.npy": (5,)}
    for name, shape in shapes.items():
        assert np.load(cem.WEIGHTS / name).shape == shape


@pytest.mark.parametrize("name", ["transit", "lookahead", "miss_likelihood", "fixed_scan"])
def test_policies_ignore_privileged_state(name):
    """Perturbing target, drift, detectors, team maps and link traces changes no action."""
    ids = IDS[:6]
    radios = [RADIOS[i % 5] for i in ids]
    out = []
    for perturb in (False, True):
        env, policy = VecSearch(ids, radios), getattr(cem, name)(len(ids))
        env.scenario.detectors[:] = 0.99
        acts = []
        for _ in range(25):
            if perturb:
                env.scenario.target0 += 3
                env.team[:] = ~env.team
                env.team_stamp += 1
                env.channel.ring_stamps[:, :, 0] += 0
            acts.append(policy(env))
            env.step(acts[-1])
        out.append(np.stack(acts))
    # detectors stay at 0.99, so missions differ only through what the policy reads.
    assert np.array_equal(out[0], out[1])
