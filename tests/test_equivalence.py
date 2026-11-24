"""New environment versus the old one, step by step (guide 5.3).

Both simulators run on the same interpreter with the same seeds and radio conditions.
Every array is compared for exact equality after every step, not only final outcomes.
"""
import numpy as np
import pytest

from baselines.scripted import Sweep, greedy
from sim.constants import DRONES, RADIOS
from sim.env_core import VecSearch

IDS = np.arange(10_000_000, 10_000_200)
RADIO_LIST = [RADIOS[i % 5] for i in IDS]

POLICIES = ["sweep", "greedy", "radio_greedy", "random"]


def make_policies(name, n, old):
    """A (new policy, old policy) pair of callables taking an environment."""
    if name == "sweep":
        return Sweep(n), old.Sweep(n)
    if name in ("greedy", "radio_greedy"):
        flag = name == "radio_greedy"
        return (lambda e: greedy(e, flag)), (lambda w: old.greedy(w, flag))
    seed = 99
    a, b = np.random.default_rng(seed), np.random.default_rng(seed)
    return (lambda e: a.integers(0, 9, (n, DRONES))), (lambda w: b.integers(0, 9, (n, DRONES)))


def assert_same(new, old, where):
    pairs = {
        "pos": (new.flight.pos, old.flight.pos), "vel": (new.flight.vel, old.flight.vel),
        "motors": (new.flight.motors, old.flight.motors), "own": (new.own, old.own),
        "remote": (new.remote, old.remote), "active": (new.active, old.active),
        "found": (new.found, old.found), "crashed": (new.crashed, old.crashed),
        "time": (new.time, old.time), "returns": (new.returns, old.returns),
        "sent": (new.channel.sent, old.sent), "received": (new.channel.received, old.received),
        "duplicate": (new.duplicate, old.duplicate), "searches": (new.searches, old.searches),
        "team": (new.team, old.team), "target": (new.target(), old.target()),
        "forecast": (new.forecast(), old.forecast()),
    }
    for key, (x, y) in pairs.items():
        assert np.array_equal(x, y), f"{key} differs ({where})"


@pytest.mark.parametrize("policy", POLICIES)
def test_200_fast_missions_match_exactly(old_mission, policy):
    n = len(IDS)
    new = VecSearch(IDS, RADIO_LIST)
    old = old_mission.Worlds(IDS, RADIO_LIST, event_radio=True)
    p_new, p_old = make_policies(policy, n, old_mission)
    assert_same(new, old, "initial")
    steps = 0
    while old.active.any():
        a_new, a_old = p_new(new), p_old(old)
        assert np.array_equal(a_new, a_old), f"actions differ at step {steps}"
        _, r_new, d_new, info = new.step(a_new)
        r_old, d_old = old.step(a_old)
        steps += 1
        assert np.array_equal(r_new, r_old) and np.array_equal(d_new, d_old)
        events = info["delivered"]
        for mine, theirs in zip((events.mission, events.dst, events.src, events.cell,
                                 events.stamp), old.new_scan_events):
            assert np.array_equal(mine, theirs), f"delivered events differ at step {steps}"
        assert_same(new, old, f"step {steps}")
    assert not new.active.any()
    assert 0 < old.found.sum() <= n
    if policy != "random":
        assert old.found.sum() > n // 2


def test_equivalence_covers_every_radio_condition():
    assert set(RADIO_LIST) == set(RADIOS)


def test_bullet_backend_matches_old_bullet(old_mission):
    """A small PyBullet comparison; the full reproduction is a Phase 4 gate."""
    pytest.importorskip("pybullet")
    import sys
    from tests.conftest import OLD
    sys.dont_write_bytecode, previous = True, sys.dont_write_bytecode
    sys.path.insert(0, str(OLD))
    try:
        from bullet_flight import BulletFlight
    finally:
        sys.path.remove(str(OLD))
        sys.dont_write_bytecode = previous
    ids = IDS[:5]
    radios = RADIO_LIST[:5]
    new = VecSearch(ids, radios, physics="bullet")
    old = old_mission.Worlds(ids, radios, flight_factory=BulletFlight)
    a, b = Sweep(5), old_mission.Sweep(5)
    try:
        for step in range(20):
            new.step(a(new))
            old.step(b(old))
            assert np.array_equal(new.flight.pos, old.flight.pos), step
            assert np.array_equal(new.crashed, old.crashed)
    finally:
        new.close()
        old.flight.close()
