"""Environment rules: geofence, crash, detection, reward, determinism, decentralization."""
import numpy as np
import pytest

from baselines.scripted import Sweep
from sim.constants import COST, DRONES, HORIZON, LINKS, SCAN
from sim.env_core import VecSearch

SCAN_ALL = np.full((1, DRONES), SCAN)


def env(**kw):
    return VecSearch([10_000_007], ["reliable"], **kw)


def put_target_under_drone(e, drone=0, detect=True):
    e.scenario.target0[:] = e.flight.pos[0, drone, :2]
    e.scenario.drift[:] = 0
    e.scenario.detectors[:] = 0.0 if detect else 0.99


def test_rewards_on_detecting_and_running_steps():
    e = env()
    put_target_under_drone(e, detect=False)
    _, r, done, info = e.step(SCAN_ALL)
    assert r[0] == pytest.approx(-COST) and not done[0] and not info["detected"][0]
    e = env()
    put_target_under_drone(e)
    _, r, done, info = e.step(SCAN_ALL)
    assert r[0] == pytest.approx(1 - COST) and done[0] and e.found[0] and e.time[0] == 1


def test_no_detection_without_scanning():
    e = env()
    put_target_under_drone(e)
    _, r, done, _ = e.step(np.full((1, DRONES), 0))
    assert not e.found[0] and not done[0] and r[0] == pytest.approx(-COST)


@pytest.mark.parametrize("uniform, hit", [(0.7499, True), (0.75, False)])
def test_detection_probability_threshold(uniform, hit):
    e = env()
    put_target_under_drone(e)
    e.scenario.detectors[:] = uniform
    e.step(SCAN_ALL)
    assert bool(e.found[0]) is hit


@pytest.mark.parametrize("offset, hit", [(3.39, True), (3.41, False)])
def test_detection_radius(offset, hit):
    e = env()
    put_target_under_drone(e)
    e.scenario.target0[0, 1] = e.flight.pos[0, 0, 1] + offset
    # Keep the other drones out of range.
    e.step(np.array([[SCAN, 0, 0]]))
    assert bool(e.found[0]) is hit


def test_crash_cancels_detection_and_ends_the_mission():
    e = env()
    put_target_under_drone(e)
    e.flight.pos[0, 0, 2] = -5.0  # cannot recover within one step
    _, r, done, info = e.step(SCAN_ALL)
    assert info["crash"][0] and not e.found[0] and done[0]
    assert r[0] == pytest.approx(-COST - 1) and e.time[0] == HORIZON


@pytest.mark.parametrize("axis, value, crash", [(0, -1.02, True), (0, -0.9, False),
                                                (1, 43.02, True), (1, 42.9, False),
                                                (2, 0.6, False)])
def test_crash_bounds(axis, value, crash):
    e = env()
    e.flight.pos[0, 0, axis] = value
    e.step(SCAN_ALL)
    assert bool(e.crashed[0]) is crash


@pytest.mark.parametrize("axis, value, crash", [
    (2, 0.3, False), (2, 0.2999, True), (0, -1.0, False), (0, -1.0001, True),
    (0, 43.0, False), (0, 43.0001, True), (1, -1.0001, True), (1, 43.0001, True)])
def test_exact_crash_thresholds(axis, value, crash):
    """The flight model is frozen so the end-of-step position is exactly the given one."""
    e = env()
    e.flight.advance = lambda command, *a: None
    e.flight.pos[0, 1, axis] = value
    _, reward, done, _ = e.step(np.full((1, DRONES), 0))
    assert bool(e.crashed[0]) is crash and bool(done[0]) is crash
    assert reward[0] == pytest.approx(-COST - crash)


def test_contact_flag_crashes_mission():
    e = env()
    e.flight.contact = np.array([True])
    _, _, done, info = e.step(SCAN_ALL)
    assert info["crash"][0] and done[0]


def test_geofence_zeroes_outward_commands():
    e = env()
    e.flight.pos[0, 0, :2] = (1.9, 20.0)
    e.flight.pos[0, 1, :2] = (40.1, 20.0)
    e.flight.pos[0, 2, :2] = (20.0, 1.9)
    e.flight.vel[:] = 0
    commands = []
    original = e.flight.advance
    e.flight.advance = lambda c, *a: (commands.append(c.copy()), original(c, *a))
    e.step(np.array([[4, 0, 6]]))  # west, east, south
    np.testing.assert_allclose(commands[0][0], 0, atol=1e-9)
    e.flight.pos[0, 0, :2] = (1.9, 20.0)
    e.step(np.array([[0, 8, 8]]))  # inward is allowed
    assert commands[1][0, 0, 0] > 3


def test_geofence_acts_only_within_two_metres():
    e = env()
    e.flight.pos[0, 0, :2] = (2.1, 20.0)
    commands = []
    original = e.flight.advance
    e.flight.advance = lambda c, *a: (commands.append(c.copy()), original(c, *a))
    e.step(np.array([[4, 8, 8]]))
    assert commands[0][0, 0, 0] < -3


def test_episode_ends_at_horizon():
    e = env()
    e.scenario.detectors[:] = 0.99
    for _ in range(HORIZON):
        _, _, done, _ = e.step(SCAN_ALL)
    assert done[0] and not e.found[0] and e.time[0] == HORIZON
    assert e.returns[0] == pytest.approx(-HORIZON * COST)


def test_finished_missions_get_no_reward():
    e = env()
    put_target_under_drone(e)
    e.step(SCAN_ALL)
    assert e.step(SCAN_ALL)[1][0] == 0


def test_comm_action_is_off_by_default_and_implemented_by_g3():
    # G3 (EXP-017) implements comm_action; its behaviour is tested in tests/test_g3.py.
    assert VecSearch([1], ["reliable"]).comm_action is False
    assert VecSearch([1], ["reliable"], comm_action=True).comm_action is True


def rollout(ids, radios, seed, steps=HORIZON):
    e = VecSearch(ids, radios)
    rng = np.random.default_rng(seed)
    frames = []
    for _ in range(steps):
        obs, r, d, info = e.step(rng.integers(0, 9, size=(len(ids), DRONES)))
        frames.append((e.flight.pos.copy(), r, d, obs["remote"], obs["own"], info["link_up"]))
    return e, frames


def test_determinism_is_bit_identical():
    ids, radios = [10_000_001, 10_000_002, 10_000_003], ["burst5", "off", "scattered"]
    a, fa = rollout(ids, radios, 3)
    b, fb = rollout(ids, radios, 3)
    for x, y in zip(fa, fb):
        for p, q in zip(x, y):
            assert np.array_equal(p, q)
    assert np.array_equal(a.returns, b.returns)


def test_reset_restores_the_initial_state():
    e, _ = rollout([10_000_004], ["burst25"], 1)
    first = e.reset()
    fresh = VecSearch([10_000_004], ["burst25"]).observe()
    for key in first:
        assert np.array_equal(first[key], fresh[key])
    assert e.active.all() and e.t == 0


def test_batch_composition_does_not_change_a_mission():
    ids = [10_000_010 + i for i in range(6)]
    radios = ["reliable", "scattered", "burst5", "burst25", "off", "scattered"]
    rng = np.random.default_rng(0)
    acts = rng.integers(0, 9, size=(HORIZON, 6, DRONES))
    batch = VecSearch(ids, radios)
    single = VecSearch(ids[3:4], radios[3:4])
    for t in range(HORIZON):
        batch.step(acts[t])
        single.step(acts[t, 3:4])
    assert np.array_equal(batch.flight.pos[3], single.flight.pos[0])
    assert batch.returns[3] == single.returns[0]


def observations_equal(a, b):
    return all(np.array_equal(a[k], b[k]) for k in a)


def test_observation_ignores_privileged_state():
    """Perturbing privileged quantities must not change what any drone observes."""
    e, _ = rollout([10_000_020, 10_000_021], ["burst25", "reliable"], 5, steps=30)
    before = e.observe()
    e.scenario.target0 += 5
    e.scenario.drift += 1
    e.scenario.detectors[:] = 0.5
    e.team[:] = ~e.team
    e.team_stamp += 3
    e.channel.trace[:] = ~e.channel.trace
    e.channel.ring_stamps += 2
    e.channel.ring_cells[:] = 1
    e.channel.watermark += 1
    assert observations_equal(before, e.observe())


def drone_view(obs, i):
    """Copies of the [mission, drone i] entries of an observation."""
    return {k: v[:, i].copy() for k, v in obs.items()}


def half_scanning_actions(rng, n=2):
    scan = rng.random((n, DRONES)) < 0.5
    return np.where(scan, SCAN, rng.integers(0, 8, (n, DRONES)))


def scanning_rollout(radio, steps=20, seed=11):
    """Half of the actions are scans, so every drone has own and received records."""
    e = VecSearch([10_000_022, 10_000_023], [radio] * 2)
    e.scenario.detectors[:] = 0.99  # no detection, so the missions stay active
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        e.step(half_scanning_actions(rng))
    assert e.active.all()
    return e


@pytest.mark.parametrize("radio", ["scattered", "burst5", "reliable"])
@pytest.mark.parametrize("i", range(DRONES))
def test_drone_observation_ignores_other_drones_data(radio, i):
    """Scans, received maps, positions and velocities of other drones stay hidden."""
    e = scanning_rollout(radio)
    before = drone_view(e.observe(), i)
    assert before["own"].any() and before["remote"].any()  # the check is not vacuous
    for j in range(DRONES):
        if j != i:
            e.own[:, j] += 7
            e.channel.remote[:, j] += 5
            e.flight.pos[:, j] += 3
            e.flight.vel[:, j] += 1
    after = drone_view(e.observe(), i)
    assert all(np.array_equal(before[k], after[k]) for k in before)
    # Positive control: the drone's own data does reach its observation.
    e.own[:, i] += 1
    e.channel.remote[:, i] += 1
    e.flight.pos[:, i] += 1
    changed = drone_view(e.observe(), i)
    assert all(not np.array_equal(before[k], changed[k]) for k in ("own", "remote", "pos"))


def received_rows(radio, only_into=None):
    """Rows of `received` for fixed actions, optionally cutting links not into one drone."""
    e = VecSearch([10_000_022, 10_000_023], [radio] * 2, event_radio=True)
    e.scenario.detectors[:] = 0.99
    if only_into is not None:
        for link, (_, dst) in enumerate(LINKS):
            if dst != only_into:
                e.channel.trace[:, :, link] = True
    rng = np.random.default_rng(11)
    rows = []
    for _ in range(20):
        obs, _, _, _ = e.step(half_scanning_actions(rng))
        r = obs["received"]
        rows += list(zip(r["mission"].tolist(), r["drone"].tolist(), r["source"].tolist(),
                         r["cell"].tolist(), r["stamp"].tolist()))
    return rows


@pytest.mark.parametrize("radio", ["scattered", "reliable"])
@pytest.mark.parametrize("i", range(DRONES))
def test_received_rows_of_a_drone_depend_only_on_links_into_it(radio, i):
    everything, cut = received_rows(radio), received_rows(radio, only_into=i)
    mine = [r for r in everything if r[1] == i]
    assert mine and mine == [r for r in cut if r[1] == i]
    assert all(source != i for _, _, source, _, _ in mine)
    # The complete list does change, which is why actors must filter it.
    assert everything != cut


def test_received_row_names_source_and_receiver():
    """Only drone 1 scans, so drones 0 and 2 each receive one record from source 1."""
    e = VecSearch([10_000_022], ["reliable"], event_radio=True)
    e.scenario.detectors[:] = 0.99
    obs, _, _, _ = e.step(np.array([[0, SCAN, 0]]))
    r = obs["received"]
    assert sorted(zip(r["drone"].tolist(), r["source"].tolist())) == [(0, 1), (2, 1)]


def test_event_radio_exposes_records_and_does_not_change_dynamics():
    ids, radios = [10_000_030 + i for i in range(4)], ["burst25"] * 4
    plain, event = VecSearch(ids, radios), VecSearch(ids, radios, event_radio=True)
    p1, p2 = Sweep(4), Sweep(4)
    for _ in range(60):
        o1, r1, _, _ = plain.step(p1(plain))
        o2, r2, _, _ = event.step(p2(event))
        assert np.array_equal(r1, r2)
        assert "received" not in o1 and "received" in o2
    assert np.array_equal(plain.flight.pos, event.flight.pos)
