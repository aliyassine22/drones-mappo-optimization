"""Gate 3 belief tests (guide section 6.4)."""
import numpy as np
import pytest
import torch

from baselines.scripted import Sweep, greedy
from belief.particles import DRIFT_LIMIT, VIEWERS, ParticleBelief
from belief.render import (ACTOR_CHANNELS, CRITIC_CHANNELS, actor_obs, critic_obs, grids)
from sim.constants import CENTERS, DETECTION_PROBABILITY, DRONES, GRID, RADIOS, RADIUS, SCAN, cell_index
from sim.env_core import VecSearch
from sim.radio import Delivered


def make(ids, radios, **kw):
    env = VecSearch(ids, radios)
    return env, ParticleBelief(env.report, env.estimated_drift, ids, **kw)


def scripted_rollout(env, belief, steps, policy=None, after=None, never_detect=True):
    if never_detect:
        env.scenario.detectors[:] = 0.99
    policy = policy or Sweep(env.n)
    for _ in range(steps):
        _, _, _, info = env.step(policy(env))
        belief.update(info, env.t)
        if after:
            after(info)


# ---- weights ---------------------------------------------------------------------------
def test_weights_sum_to_one_after_every_update():
    ids = list(range(10_600_000, 10_600_010))
    # A high trigger makes resampling frequent, so the check covers resampled sets.
    env, belief = make(ids, [RADIOS[i % 5] for i in ids], ess_fraction=0.9)

    def check(_):
        sums = belief.weights().double().sum(-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    scripted_rollout(env, belief, 90, after=check)
    assert belief.resample_log  # the check covered resampled particle sets


# ---- exactness -------------------------------------------------------------------------
REPORT = np.array([[21.0, 22.0]])
ESTIMATE = np.array([[0.05, -0.02]])
PATTERN = [(5, (18.0, 18.0)), (10, (22.0, 21.0)), (15, (24.0, 25.0)), (20, (20.0, 24.0)),
           (25, (23.0, 22.0)), (30, (17.0, 22.0))]


def simulate_all_miss(n, rng):
    """Independent Monte Carlo: final positions of n simulated missions that missed.

    Drifts are drawn by rejection from the estimate, not by importance weighting.
    """
    x0 = np.clip(REPORT + rng.normal(0, 6.8, (n, 2)), 2, 40)
    d = np.empty((n, 2))
    for k in range(2):
        out = []
        while sum(map(len, out)) < n:
            s = ESTIMATE[0, k] + rng.normal(0, 0.04, 4 * n)
            out.append(s[np.abs(s) <= 0.095])
        d[:, k] = np.concatenate(out)[:n]
    alive = np.ones(n, bool)
    for t, z in PATTERN:
        x = np.clip(x0 + d * t, 1, 41)
        inside = np.linalg.norm(x - np.array(z), axis=1) <= RADIUS
        alive &= ~(inside & (rng.random(n) < DETECTION_PROBABILITY))
    return np.clip(x0 + d * 30, 1, 41)[alive], alive.mean()


@pytest.mark.parametrize("sampling", ["posterior", "prior"])
def test_exactness_against_simulated_missions(sampling):
    n = 200_000
    belief = ParticleBelief(REPORT, ESTIMATE, [10_600_100], n=n, dtype=torch.float64,
                            resample=False, drift_sampling=sampling)
    survival = 1.0
    for t, z in PATTERN:
        xy = np.array([z + (4.0,)])
        scans = np.array([[True, False, False]])
        positions = np.broadcast_to(np.array([z]), (1, DRONES, 2))
        survival *= 1 - float(belief.detection_probability(scans, positions, t)[0])
        belief.apply_misses([0], [0], xy[:, :2], [t])
    final, alive = simulate_all_miss(n, np.random.default_rng(7))
    assert len(final) > 50_000
    # The chained predicted miss probability equals the simulated all-miss frequency.
    assert abs(survival - alive) < 0.01
    x = belief.positions(30)[0, 0].numpy()
    w = belief.weights()[0, 0].numpy()
    regions = [((10, 18), (12, 20)), ((18, 26), (18, 26)), ((24, 34), (20, 30)),
               ((14, 20), (24, 32)), ((1, 41), (1, 22)), ((20, 22), (1, 41))]
    for (xa, xb), (ya, yb) in regions:
        def mass(p):
            return (p[:, 0] >= xa) & (p[:, 0] < xb) & (p[:, 1] >= ya) & (p[:, 1] < yb)
        assert abs(w[mass(x)].sum() - mass(final).mean()) < 0.01
    # And the scans did change the belief, so the comparison is not vacuous.
    prior = ParticleBelief(REPORT, ESTIMATE, [10_600_100], n=n, dtype=torch.float64,
                           resample=False, drift_sampling=sampling)
    (xa, xb), (ya, yb) = regions[1]
    px, pw = prior.positions(30)[0, 0].numpy(), prior.weights()[0, 0].numpy()
    inside = (px[:, 0] >= xa) & (px[:, 0] < xb) & (px[:, 1] >= ya) & (px[:, 1] < yb)
    inside_post = (x[:, 0] >= xa) & (x[:, 0] < xb) & (x[:, 1] >= ya) & (x[:, 1] < yb)
    assert pw[inside].sum() - w[inside_post].sum() > 0.05


def test_both_drift_samplings_represent_the_same_distribution():
    est = np.array([[0.12, -0.09]])  # an estimate outside the drift bounds
    a = ParticleBelief(REPORT, est, [1], n=200_000, resample=False, drift_sampling="posterior")
    b = ParticleBelief(REPORT, est, [2], n=200_000, resample=False, drift_sampling="prior")
    assert (a.d.abs() <= DRIFT_LIMIT + 1e-7).all()
    for k in range(2):
        ma = (a.weights()[0, 0] * a.d[0, 0, :, k]).sum()
        mb = (b.weights()[0, 0] * b.d[0, 0, :, k]).sum()
        sa = ((a.weights()[0, 0] * (a.d[0, 0, :, k] - ma) ** 2).sum()) ** 0.5
        sb = ((b.weights()[0, 0] * (b.d[0, 0, :, k] - mb) ** 2).sum()) ** 0.5
        assert abs(float(ma - mb)) < 4e-4 and abs(float(sa - sb)) < 4e-4


# ---- calibration -----------------------------------------------------------------------
def test_calibration_over_5000_missions():
    """Detections among scanning steps match the mean predicted q_t (binomial 95%).

    The steps are also binned by predicted level. Binning by the tested estimate itself
    would select on its particle noise, so the level comes from an independent particle set.
    """
    ids = np.arange(10_620_000, 10_625_000)
    total_q = variance = detections = steps = 0.0
    bins = np.zeros((3, 3))  # predicted sum, variance, detections by predicted level
    for a in range(0, len(ids), 500):
        b = ids[a:a + 500]
        env, belief = make(b, [RADIOS[i % 5] for i in b])
        level = ParticleBelief(env.report, env.estimated_drift, b + 50_000_000)
        while env.active.any():
            _, _, _, info = env.step(greedy(env, True))
            # The guide sets q_t = 0 on crash steps (detection is cancelled).
            use = info["running"] & ~info["crash"] & info["scans"].any(1)
            scans, pos = info["scans"], info["positions"]
            q = belief.detection_probability(scans, pos, env.t).double().numpy()[use]
            lv = level.detection_probability(scans, pos, env.t).double().numpy()[use]
            hit = info["detected"][use]
            total_q += q.sum()
            variance += (q * (1 - q)).sum()
            detections += hit.sum()
            steps += use.sum()
            for k, (lo, hi) in enumerate(((0, .02), (.02, .08), (.08, 1.01))):
                m = (lv >= lo) & (lv < hi)
                bins[k] += (q[m].sum(), (q[m] * (1 - q[m])).sum(), hit[m].sum())
            belief.update(info, env.t)
            level.update(info, env.t)
    assert steps > 50_000
    z_total = (detections - total_q) / np.sqrt(variance)
    print(f"calibration: {int(detections)} detections, {total_q:.1f} predicted, z {z_total:.2f}")
    assert abs(z_total) <= 1.96
    z = (bins[:, 2] - bins[:, 0]) / np.sqrt(bins[:, 1])
    assert (bins[:, 0] > 50).all()
    assert (np.abs(z) < 3.0).all(), z


# ---- delayed and duplicate updates -------------------------------------------------------
def random_records(rng, n):
    rows = []
    seen = set()
    while len(rows) < n:
        key = (int(rng.integers(3)), int(rng.integers(3)), int(rng.integers(1, 60)))
        if key not in seen and key[0] != key[1]:
            seen.add(key)
            rows.append((0, key[0], key[1], int(rng.integers(GRID * GRID)), key[2]))
    return rows


def delivered(rows):
    return Delivered(*(np.array(c, dtype=int) for c in zip(*rows)))


def test_late_update_equals_on_time_update():
    rng = np.random.default_rng(0)
    rows = random_records(rng, 40)
    kw = {"dtype": torch.float64, "resample": False, "n": 4000}
    on_time = ParticleBelief(REPORT, ESTIMATE, [3], **kw)
    for row in sorted(rows, key=lambda r: r[4]):
        on_time.apply_records(delivered([row]))
    late = ParticleBelief(REPORT, ESTIMATE, [3], **kw)
    for k in rng.permutation(len(rows)):
        late.apply_records(delivered([rows[k]]))
    in_one = ParticleBelief(REPORT, ESTIMATE, [3], **kw)
    in_one.apply_records(delivered(rows))
    assert torch.allclose(on_time.logw, late.logw, atol=1e-9)
    assert torch.allclose(on_time.logw, in_one.logw, atol=1e-9)
    prior = ParticleBelief(REPORT, ESTIMATE, [3], **kw)
    assert not torch.allclose(prior.logw, late.logw, atol=1e-3)


def test_late_record_uses_its_own_stamp_not_the_delivery_time():
    kw = {"dtype": torch.float64, "resample": False, "n": 4000}
    a, b = ParticleBelief(REPORT, ESTIMATE, [3], **kw), ParticleBelief(REPORT, ESTIMATE, [3], **kw)
    cell = int(cell_index(np.array([21.0, 22.0])))
    a.apply_records(delivered([(0, 1, 0, cell, 5)]))
    b.apply_records(delivered([(0, 1, 0, cell, 60)]))
    assert not torch.allclose(a.logw, b.logw, atol=1e-3)


def test_records_are_applied_once():
    kw = {"dtype": torch.float64, "resample": False, "n": 2000}
    rows = [(0, 1, 0, 100, 5), (0, 1, 2, 100, 5), (0, 2, 0, 100, 5)]
    once, twice = ParticleBelief(REPORT, ESTIMATE, [3], **kw), ParticleBelief(REPORT, ESTIMATE, [3], **kw)
    once.apply_records(delivered(rows))
    twice.apply_records(delivered(rows + rows))          # duplicated in one call
    twice.apply_records(delivered(rows[:2]))             # retransmitted later
    assert torch.equal(once.logw, twice.logw)
    # Receivers and sources are distinct records.
    single = ParticleBelief(REPORT, ESTIMATE, [3], **kw)
    single.apply_records(delivered(rows[:1]))
    assert not torch.allclose(single.logw[0, 2], once.logw[0, 2])


# ---- what each viewer knows -------------------------------------------------------------
def tracked_run(radio, seed, other_seed, steps=60):
    """Drone 0 repeats the same actions; the other drones' actions depend on `other_seed`.

    The high trigger makes every viewer resample several times."""
    ids = [10_600_200, 10_600_201]
    env, belief = make(ids, [radio] * 2, ess_fraction=0.999)
    env.scenario.detectors[:] = 0.99
    mine, other = np.random.default_rng(seed), np.random.default_rng(other_seed)
    for _ in range(steps):
        a = np.empty((2, DRONES), int)
        s0 = mine.random((2, 1)) < 0.5
        a[:, :1] = np.where(s0, SCAN, mine.integers(0, 8, (2, 1)))
        s = other.random((2, 2)) < 0.5
        a[:, 1:] = np.where(s, SCAN, other.integers(0, 8, (2, 2)))
        _, _, _, info = env.step(a)
        belief.update(info, env.t)
    return env, belief


def test_radio_off_local_belief_depends_only_on_own_scans():
    e1, b1 = tracked_run("off", 1, 2)
    e2, b2 = tracked_run("off", 1, 99)
    assert any(r.viewer == 1 for r in b1.resample_log)  # drone 0's set was resampled
    assert any(r.viewer == 0 for r in b1.resample_log)  # and so was the global one
    assert not torch.equal(b1.logw[:, 2], b2.logw[:, 2])  # the other drones really differ
    assert torch.equal(b1.x0[:, 1], b2.x0[:, 1]) and torch.equal(b1.logw[:, 1], b2.logw[:, 1])
    assert not torch.equal(b1.logw[:, 0], b2.logw[:, 0])
    # The rendered actor input of drone 0 is identical too, even with resampling.
    g1, g2 = actor_obs(e1.observe(), b1)[:, 0], actor_obs(e2.observe(), b2)[:, 0]
    assert torch.equal(g1, g2)


def test_local_belief_ignores_undelivered_scans_with_lossy_radio():
    """Cutting every link into drone 0 removes exactly what other drones could have told it."""
    out = []
    for other in (2, 99):
        ids = [10_600_210]
        env, belief = make(ids, ["scattered"], ess_fraction=0.999)
        env.scenario.detectors[:] = 0.99
        env.channel.trace[:, :, :] = True  # nothing is ever delivered
        mine, rng = np.random.default_rng(5), np.random.default_rng(other)
        for _ in range(50):
            a = np.empty((1, DRONES), int)
            a[:, 0] = SCAN if mine.random() < 0.5 else mine.integers(0, 8)
            a[:, 1:] = np.where(rng.random(2) < 0.5, SCAN, rng.integers(0, 8, 2))
            _, _, _, info = env.step(a)
            belief.update(info, env.t)
        out.append(belief)
    assert torch.equal(out[0].logw[:, 1], out[1].logw[:, 1])
    assert torch.equal(out[0].x0[:, 1], out[1].x0[:, 1])
    assert any(r.viewer == 1 for r in out[0].resample_log)
    assert not torch.equal(out[0].logw[:, 0], out[1].logw[:, 0])


def test_resampling_of_one_viewer_never_changes_another():
    """Force the global viewer to resample; the drones' particles and weights stay put."""
    _, belief = tracked_run("off", 1, 2, steps=1)
    before = (belief.x0.clone(), belief.d.clone(), belief.logw.clone())
    belief.logw[:, 0, 1:] -= 40.0  # nearly all weight on one particle
    belief.logw[:, 0] -= torch.logsumexp(belief.logw[:, 0], -1, keepdim=True)
    belief.resample_if_needed(2)
    assert [r.viewer for r in belief.resample_log][-2:] == [0, 0]
    assert torch.equal(belief.x0[:, 1:], before[0][:, 1:])
    assert torch.equal(belief.d[:, 1:], before[1][:, 1:])
    assert torch.equal(belief.logw[:, 1:], before[2][:, 1:])


def test_reliable_local_and_global_differ_only_by_cell_quantization():
    """A global belief fed cell centres for teammates' scans equals the local belief."""
    ids = [10_600_220, 10_600_221]
    env, belief = make(ids, ["reliable"] * 2, resample=False, dtype=torch.float64)
    reference = ParticleBelief(env.report, env.estimated_drift, ids, resample=False,
                               dtype=torch.float64)
    env.scenario.detectors[:] = 0.99
    rng = np.random.default_rng(8)
    for _ in range(40):
        a = np.where(rng.random((2, DRONES)) < 0.5, SCAN, rng.integers(0, 8, (2, DRONES)))
        _, _, _, info = env.step(a)
        belief.update(info, env.t)
        rows, drones = np.nonzero(info["scans"])
        xy = info["positions"][rows, drones, :2]
        for viewer in range(DRONES):  # rebuild each local belief from all scans
            exact = drones == viewer
            z = np.where(exact[:, None], xy, CENTERS[cell_index(xy)])
            reference.apply_misses(rows, np.full(len(rows), 1 + viewer), z, np.full(len(rows), env.t))
    assert torch.allclose(belief.logw[:, 1:], reference.logw[:, 1:], atol=1e-9)
    # Quantization is the only difference: exact positions give the global belief.
    assert not torch.allclose(belief.logw[:, 1], belief.logw[:, 0], atol=1e-3)


# ---- detection probability ---------------------------------------------------------------
def test_detection_probability_properties():
    belief = ParticleBelief(REPORT, ESTIMATE, [4], n=50_000, dtype=torch.float64, resample=False)
    z = np.zeros((1, DRONES, 2))
    z[:] = (21.0, 22.0)
    none = belief.detection_probability(np.zeros((1, DRONES), bool), z, 10)
    one = belief.detection_probability(np.array([[True, False, False]]), z, 10)
    two = belief.detection_probability(np.array([[True, True, False]]), z, 10)
    far = z.copy()
    far[0, 1] = (30.0, 22.0)
    apart = belief.detection_probability(np.array([[True, True, False]]), far, 10)
    assert float(none[0]) == 0.0
    mass = float(one[0]) / 0.75
    # Two drones on one spot: 1 - 0.25^2, not 2 * 0.75 (product formula).
    assert float(two[0]) == pytest.approx(mass * (1 - 0.25 ** 2), rel=1e-9)
    assert float(one[0]) < float(two[0]) < 2 * float(one[0])
    assert float(apart[0]) > float(one[0]) and 0 <= float(apart[0]) <= 1


# ---- determinism and rendering -----------------------------------------------------------
def test_beliefs_are_deterministic_and_independent_of_batch_composition():
    ids = [10_600_300, 10_600_301, 10_600_302]
    runs = []
    for sel in ([0, 1, 2], [1]):
        env, belief = make([ids[k] for k in sel], ["burst5"] * len(sel), ess_fraction=0.9)
        scripted_rollout(env, belief, 70)
        runs.append((sel, belief))
    assert runs[0][1].resample_log  # resampling happened
    assert torch.equal(runs[0][1].logw[1], runs[1][1].logw[0])
    assert torch.equal(runs[0][1].x0[1], runs[1][1].x0[0])


def test_resampling_preserves_the_belief_mean_and_is_logged():
    env, belief = make([10_600_310], ["reliable"])
    belief.logw[0, 0] = torch.randn(belief.n) * 4
    belief.logw[0, 0] -= torch.logsumexp(belief.logw[0, 0], 0)
    before = (belief.weights()[0, 0, :, None] * belief.positions(20)[0, 0]).sum(0)
    ess = float(belief.ess()[0, 0])
    assert ess < belief.n / 4
    belief.resample_if_needed(20)
    event = belief.resample_log[-1]
    assert (event.mission, event.viewer, event.t) == (0, 0, 20)
    assert event.ess == pytest.approx(ess)
    assert float(belief.ess()[0, 0]) == pytest.approx(belief.n, rel=1e-3)
    after = (belief.weights()[0, 0, :, None] * belief.positions(20)[0, 0]).sum(0)
    assert torch.allclose(before, after, atol=0.6)
    count = len(belief.resample_log)
    belief.resample_if_needed(21)
    assert len(belief.resample_log) == count  # healthy sets are left alone


def test_grids_and_network_channels():
    ids = [10_600_320, 10_600_321]
    env, belief = make(ids, ["reliable", "off"])
    scripted_rollout(env, belief, 25)
    g = grids(belief, env.t)
    assert g.shape == (2, VIEWERS, GRID, GRID)
    assert torch.allclose(g.sum((-1, -2)), torch.ones(2, VIEWERS), atol=1e-4)
    # The histogram agrees with a direct count for one viewer.
    pos = belief.positions(env.t)[0, 2].numpy()
    direct = np.zeros(GRID * GRID)
    np.add.at(direct, cell_index(pos), belief.weights()[0, 2].numpy())
    np.testing.assert_allclose(g[0, 2].numpy().ravel(), direct, atol=1e-5)
    obs = env.observe()
    actor = actor_obs(obs, belief)
    critic = critic_obs(env.flight.pos, env.t, belief)
    assert actor.shape == (2, DRONES, ACTOR_CHANNELS, GRID, GRID)
    assert critic.shape == (2, CRITIC_CHANNELS, GRID, GRID)
    assert torch.allclose(actor[:, :, 0], g[:, 1:])
    row = int(cell_index(env.flight.pos[0, 1, :2]))
    assert float(actor[0, 1, 1].flatten()[row]) == 1.0 and float(actor[0, 1, 1].sum()) == 1.0
    assert torch.allclose(actor[:, :, 3], torch.full_like(actor[:, :, 3], env.t / 100))
    # Scan recency is 1 at age 0 and decays.
    last = int(obs["own"][0, 0].max())
    assert float(actor[0, 0, 2].max()) == pytest.approx(np.exp(-(env.t - last) / 17), rel=1e-5)
    assert torch.allclose(critic[:, 0], g[:, 0]) and torch.allclose(critic[:, 1:4], g[:, 1:])


def test_networks_inputs_do_not_depend_on_the_true_target_or_drift():
    ids = [10_600_330]
    env, belief = make(ids, ["burst25"])
    scripted_rollout(env, belief, 20)
    a0, c0 = actor_obs(env.observe(), belief), critic_obs(env.flight.pos, env.t, belief)
    env.scenario.target0 += 3
    env.scenario.drift += 1
    env.channel.trace[:] = ~env.channel.trace
    env.team[:] = ~env.team
    assert torch.equal(a0, actor_obs(env.observe(), belief))
    assert torch.equal(c0, critic_obs(env.flight.pos, env.t, belief))


def test_actor_obs_does_not_use_the_global_belief():
    """Changing viewer 0 or another drone's belief leaves drone i's actor input unchanged."""
    ids = [10_600_340]
    env, belief = make(ids, ["scattered"])
    scripted_rollout(env, belief, 30)
    obs = env.observe()
    before = actor_obs(obs, belief)
    belief.logw[:, 0] = torch.randn_like(belief.logw[:, 0])
    belief.x0[:, 0] += 5
    assert torch.equal(before, actor_obs(obs, belief))
    for i in range(DRONES):
        env2, fresh = make(ids, ["scattered"])
        scripted_rollout(env2, fresh, 30)
        for j in range(DRONES):
            if j != i:
                fresh.logw[:, 1 + j] = torch.randn_like(fresh.logw[:, 1 + j])
                fresh.x0[:, 1 + j] += 5
        after = actor_obs(obs, fresh)
        assert torch.equal(before[:, i], after[:, i])
        assert not torch.equal(before[:, (i + 1) % DRONES, 0], after[:, (i + 1) % DRONES, 0])


def test_one_miss_scales_covered_weights_by_exactly_a_quarter():
    belief = ParticleBelief(REPORT, ESTIMATE, [5], n=5000, dtype=torch.float64, resample=False)
    z, t = np.array([21.0, 22.0]), 12
    x = belief.positions(t)[0, 0]
    inside = ((x - torch.as_tensor(z)) ** 2).sum(-1) <= RADIUS ** 2
    assert 0 < int(inside.sum()) < belief.n
    before = belief.weights()[0, 0].clone()
    belief.apply_misses([0], [0], z[None], [t])
    after = belief.weights()[0, 0]
    ratio = after / before
    covered, free = ratio[inside], ratio[~inside]
    assert torch.allclose(covered, covered[0].expand_as(covered), rtol=1e-9)
    assert torch.allclose(free, free[0].expand_as(free), rtol=1e-9)
    assert float(covered[0] / free[0]) == pytest.approx(1 - DETECTION_PROBABILITY, rel=1e-9)


def test_particle_positions_follow_the_target_clip_rule():
    belief = ParticleBelief(REPORT, ESTIMATE, [5], n=8, dtype=torch.float64)
    belief.x0[0, 0, :4] = torch.tensor([[2.0, 40.0], [40.0, 2.0], [2.0, 2.0], [21.0, 21.0]])
    belief.d[0, 0, :4] = torch.tensor([[-0.095, 0.095], [0.095, -0.095], [-0.095, -0.095], [0.01, 0.02]])
    expected = np.clip(belief.x0[0, 0, :4].numpy() + belief.d[0, 0, :4].numpy() * 90, 1, 41)
    np.testing.assert_allclose(belief.positions(90)[0, 0, :4].numpy(), expected, atol=1e-12)
    assert expected.min() == 1.0 and expected.max() == 41.0  # both bounds are reached
    # The miss update uses the same rule: (1, 41) is within 3.4 m of this scan, (2, 40) is not.
    belief.logw[:] = 0.0
    belief.apply_misses([0], [0], np.array([[-1.5, 41.0]]), [90])
    w = belief.weights()[0, 0]
    assert float(w[0]) < float(w[3])


def test_critic_position_and_time_channels():
    env, belief = make([10_600_350, 10_600_351], ["reliable"] * 2)
    scripted_rollout(env, belief, 17)
    critic = critic_obs(env.flight.pos, env.t, belief)
    for m in range(2):
        for d in range(DRONES):
            plane = critic[m, 4 + d].numpy().ravel()
            cell = int(cell_index(env.flight.pos[m, d, :2]))
            assert plane[cell] == 1.0 and plane.sum() == 1.0
    assert torch.allclose(critic[:, 7], torch.full_like(critic[:, 7], 17 / 100))
