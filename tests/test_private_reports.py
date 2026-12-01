"""Private-report variant (difficulty `private`, EXP-007): reports, radio, beliefs, leakage."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from baselines import cem_policies as cem
from baselines.scripted import greedy
from belief.particles import GLOBAL, VIEWERS, ParticleBelief
from belief.render import actor_obs
from sim.constants import DRONES, RADIOS, REPORT_HIGH, REPORT_LOW, SCAN
from sim.env_core import VecSearch
from sim.radio import HEADER_BYTES, RECORD_BYTES, DeliveredReports
from sim.scenario import make_scenario

SIGMA = 6.8
DATA = Path(__file__).with_name("data")


def make(ids, radios, **kw):
    env = VecSearch(ids, radios, difficulty="private")
    return env, ParticleBelief.from_env(env, **kw)


def random_actions(rng, n):
    return np.where(rng.random((n, DRONES)) < 0.5, SCAN, rng.integers(0, 8, (n, DRONES)))


# ---- reports ---------------------------------------------------------------------------------
def test_private_variant_keeps_the_standard_mission_and_hides_the_public_report():
    ids = np.arange(10_630_900, 10_630_950)
    std, prv = make_scenario(ids), make_scenario(ids, private=True)
    for k in ("target0", "drift", "estimated_drift", "detectors"):
        assert np.array_equal(getattr(std, k), getattr(prv, k))
    assert np.isnan(prv.report).all() and np.array_equal(prv.anchor, std.report)
    env = VecSearch(ids, ["reliable"] * len(ids), difficulty="private")
    with pytest.raises(AttributeError):
        env.report
    with pytest.raises(AttributeError):
        env.forecast()
    obs = env.observe()
    assert np.array_equal(obs["report"], prv.private_reports)
    # At t = 0 each drone holds only its own report.
    eye = np.eye(DRONES, dtype=bool)
    assert (np.isnan(obs["reports"][:, ~eye]).all()
            and np.array_equal(obs["reports"][:, eye], prv.private_reports))
    # No observation value equals the anchor (the withheld public report).
    for v in obs.values():
        if isinstance(v, np.ndarray) and v.shape[-1:] == (2,):
            pairs = v.reshape(len(ids), -1, 2)
            assert not np.isclose(pairs, prv.anchor[:, None]).all(-1).any()


def test_reports_are_independent_per_drone_with_sigma_6_8():
    ids = np.arange(10_631_000, 10_636_000)
    s = make_scenario(ids, private=True)
    err = s.private_reports - s.target0[:, None]                         # (N, DRONES, 2)
    assert np.abs(err.mean((0, 1))).max() < 0.15
    assert np.abs(err.std((0, 1)) - SIGMA).max() < 0.1
    flat = err.transpose(0, 2, 1).reshape(-1, DRONES)                   # rows: mission x axis
    corr = np.corrcoef(flat.T)
    assert np.abs(corr[~np.eye(DRONES, dtype=bool)]).max() < 0.03
    # Also independent of the withheld anchor's own error.
    anchor_err = (s.anchor - s.target0).reshape(-1)
    for i in range(DRONES):
        assert abs(np.corrcoef(anchor_err, err[:, i].reshape(-1))[0, 1]) < 0.03


def test_report_record_travels_on_the_scan_links_once_and_costs_one_record():
    ids = [10_630_010]
    env = VecSearch(ids, ["scattered"], difficulty="private")
    trace = env.channel.trace  # (HORIZON, missions, links)
    trace[:] = True
    trace[4, 0, 0] = False      # step 5: only link 0 (drone 0 -> drone 1) is up
    trace[7, 0, 0] = False      # step 8: the same link again
    for t in range(1, 10):
        sent = env.channel.sent.copy()
        _, _, _, info = env.step(np.full((1, DRONES), 8 if t > 3 else 0))
        d = info["delivered_reports"]
        got = list(zip(d.mission.tolist(), d.dst.tolist(), d.src.tolist()))
        assert got == ([(0, 1, 0)] if t == 5 else [])
        # Every running drone sends its report record (plus its scan records) on every link.
        scans = np.count_nonzero(env.channel.ring_stamps[0], axis=-1)
        assert env.channel.sent[0] - sent[0] == sum(
            2 * (HEADER_BYTES + RECORD_BYTES * (scans[s] + 1)) for s in range(DRONES))
    known = env.channel.report_known[0]
    assert known[1, 0] and known.sum() == DRONES + 1
    assert np.isnan(env.observe()["reports"][0, 2]).sum() == 4  # drone 2 holds only its own


def test_reliable_delivers_every_report_at_step_one_and_off_never():
    ids = list(range(10_630_020, 10_630_025))
    env = VecSearch(ids, ["reliable"] * 5, difficulty="private")
    _, _, _, info = env.step(np.zeros((5, DRONES), int))
    assert len(info["delivered_reports"].mission) == 5 * DRONES * (DRONES - 1)
    assert env.channel.report_known.all()
    _, _, _, info = env.step(np.zeros((5, DRONES), int))
    assert len(info["delivered_reports"].mission) == 0
    off = VecSearch(ids, ["off"] * 5, difficulty="private")
    for _ in range(30):
        _, _, _, info = off.step(np.zeros((5, DRONES), int))
        assert len(info["delivered_reports"].mission) == 0
    assert np.array_equal(off.channel.report_known, np.broadcast_to(np.eye(DRONES), (5, 3, 3)))


# ---- beliefs ---------------------------------------------------------------------------------
def test_a_delivered_report_changes_only_the_receivers_belief_at_most_once():
    ids = [10_630_030, 10_630_031]
    env, belief = make(ids, ["off"] * 2, dtype=torch.float64, resample=False)
    before = belief.logw.clone()
    one = DeliveredReports(np.array([1]), np.array([2]), np.array([0]))  # m1: 0 -> drone 2
    belief.apply_reports(one)
    changed = ~torch.isclose(belief.logw, before, rtol=0, atol=0).all(-1)
    expected = torch.zeros((2, VIEWERS), dtype=torch.bool)
    expected[1, 1 + 2] = True
    assert torch.equal(changed, expected)
    # The change is exactly the likelihood factor N(r_0; x0, sigma^2), renormalized.
    r = torch.as_tensor(env.scenario.private_reports[1, 0])
    ll = -((belief.x0[1, 3] - r) ** 2).sum(-1) / (2 * SIGMA ** 2)
    ref = before[1, 3] + ll
    assert torch.allclose(belief.logw[1, 3], ref - torch.logsumexp(ref, 0), atol=1e-12)
    after = belief.logw.clone()
    belief.apply_reports(one)                                              # again: ignored
    belief.apply_reports(DeliveredReports(np.array([0, 0]), np.array([1, 1]), np.array([1, 1])))
    assert torch.equal(belief.logw, after)                                 # own report: ignored
    # Listed twice in one call = applied once.
    _, b2 = make(ids, ["off"] * 2, dtype=torch.float64, resample=False)
    b2.apply_reports(DeliveredReports(np.array([1, 1]), np.array([2, 2]), np.array([0, 0])))
    assert torch.equal(b2.logw, after)


def test_env_deliveries_reach_the_belief_once_through_update():
    ids = [10_630_040, 10_630_041]
    env, belief = make(ids, ["burst5", "scattered"], resample=False, dtype=torch.float64)
    env.scenario.detectors[:] = 0.99
    applied = []
    original = belief.apply_reports

    def spy(d):
        applied.extend(zip(d.mission.tolist(), d.dst.tolist(), d.src.tolist()))
        original(d)

    belief.apply_reports = spy
    rng = np.random.default_rng(1)
    for _ in range(60):
        _, _, _, info = env.step(random_actions(rng, 2))
        belief.update(info, env.t)
    assert len(applied) == len(set(applied)) == 2 * DRONES * (DRONES - 1)
    assert belief._report_seen.all()


def tracked(radio, other_reports_shift, steps=50, seed=3):
    """Drone 0 repeats the same actions; the other drones' reports are shifted."""
    ids = [10_630_050, 10_630_051]
    env = VecSearch(ids, [radio] * 2, difficulty="private")
    env.scenario.private_reports[:, 1:] += other_reports_shift
    env.scenario.detectors[:] = 0.99
    belief = ParticleBelief.from_env(env, ess_fraction=0.999)  # frequent resampling
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        _, _, _, info = env.step(random_actions(rng, 2))
        belief.update(info, env.t)
    return env, belief


def test_radio_off_local_belief_uses_only_the_own_report():
    e1, b1 = tracked("off", 0.0)
    e2, b2 = tracked("off", 5.0)
    assert any(r.viewer == 1 for r in b1.resample_log)
    for v in (1,):  # drone 0
        assert torch.equal(b1.x0[:, v], b2.x0[:, v]) and torch.equal(b1.logw[:, v], b2.logw[:, v])
    assert torch.equal(actor_obs(e1.observe(), b1)[:, 0], actor_obs(e2.observe(), b2)[:, 0])
    for v in (GLOBAL, 2, 3):
        assert not torch.equal(b1.logw[:, v], b2.logw[:, v])
    # With the radio on, the same shift does reach drone 0 (the check is not vacuous).
    r1, rb1 = tracked("reliable", 0.0)
    r2, rb2 = tracked("reliable", 5.0)
    assert not torch.equal(rb1.x0[:, 1], rb2.x0[:, 1])   # (logw is uniform after resampling)
    assert not torch.equal(actor_obs(r1.observe(), rb1)[:, 0], actor_obs(r2.observe(), rb2)[:, 0])


def test_belief_ignores_undelivered_reports_on_a_lossy_link():
    """Every link into drone 0 cut: drone 0's belief never depends on the others' reports."""
    out = []
    for shift in (0.0, 4.0):
        ids = [10_630_060]
        env = VecSearch(ids, ["burst25"], difficulty="private")
        env.scenario.private_reports[:, 1:] += shift
        env.scenario.detectors[:] = 0.99
        for link, (src, dst) in enumerate([(a, b) for a in range(3) for b in range(3) if a != b]):
            if dst == 0:
                env.channel.trace[:, :, link] = True
        belief = ParticleBelief.from_env(env)
        rng = np.random.default_rng(7)
        for _ in range(50):
            _, _, _, info = env.step(random_actions(rng, 1))
            belief.update(info, env.t)
        known = env.channel.report_known[0]
        assert known[1:].all() and not known[0, 1:].any()
        out.append(belief)
    assert torch.equal(out[0].logw[:, 1], out[1].logw[:, 1])
    assert torch.equal(out[0].x0[:, 1], out[1].x0[:, 1])
    assert not torch.equal(out[0].x0[:, 2], out[1].x0[:, 2])   # drone 1's belief did change


def test_global_belief_uses_all_three_reports():
    ids = [10_630_070]
    env, belief = make(ids, ["off"], dtype=torch.float64)
    for j in range(DRONES):
        env2 = VecSearch(ids, ["off"], difficulty="private")
        env2.scenario.private_reports[:, j] += 3.0
        b2 = ParticleBelief.from_env(env2, dtype=torch.float64)
        assert not torch.equal(b2.x0[:, GLOBAL], belief.x0[:, GLOBAL])
        for i in range(DRONES):  # drone i's initial belief moves only with its own report
            assert torch.equal(b2.x0[:, 1 + i], belief.x0[:, 1 + i]) == (i != j)


def _posterior_stats(x, w):
    mean = (w[:, None] * x).sum(0)
    regions = [((2, 2.0001), (1, 41)), ((1, 41), (39.9999, 40.0001)), ((2, 8), (30, 40)),
               ((8, 16), (30, 40)), ((2, 10), (20, 30)), ((1, 41), (1, 30))]
    mass = [w[(x[:, 0] >= xa) & (x[:, 0] < xb) & (x[:, 1] >= ya) & (x[:, 1] < yb)].sum()
            for (xa, xb), (ya, yb) in regions]
    return mean, np.array(mass)


def test_private_prior_and_report_likelihood_are_exact_near_the_corner():
    """Global belief (importance draw, clip point masses included) vs brute force.

    Brute force: x0 from the generator itself, clip(U(box) + N(0, sigma^2), 2, 40), weighted by
    the three report likelihoods. A drone that received both other reports must agree too.
    """
    reports = np.array([[[1.0, 42.0], [4.5, 37.0], [0.5, 41.0]]])      # target near (2, 40)
    est = np.array([[0.0, 0.0]])
    belief = ParticleBelief(None, est, [5], n=400_000, dtype=torch.float64, resample=False,
                            difficulty="private", reports=reports)
    belief.apply_reports(DeliveredReports(np.array([0, 0]), np.array([0, 0]), np.array([1, 2])))
    rng = np.random.default_rng(11)
    x = np.clip(rng.uniform(REPORT_LOW, REPORT_HIGH, (4_000_000, 2))
                + rng.normal(0, SIGMA, (4_000_000, 2)), 2, 40)
    logw = -((x[:, None] - reports[0][None]) ** 2).sum((-1, -2)) / (2 * SIGMA ** 2)
    w = np.exp(logw - logw.max())
    w /= w.sum()
    assert 1 / (w ** 2).sum() > 20_000
    ref_mean, ref_mass = _posterior_stats(x, w)
    assert ref_mass[0] > 0.05 and ref_mass[1] > 0.05      # the point masses matter here
    for viewer in (GLOBAL, 1):
        xv = belief.x0[0, viewer].numpy()
        wv = belief.weights()[0, viewer].numpy()
        mean, mass = _posterior_stats(xv, wv)
        assert np.abs(mean - ref_mean).max() < 0.1, (viewer, mean, ref_mean)
        assert np.abs(mass - ref_mass).max() < 0.01, (viewer, mass, ref_mass)
    # A drone holding only its own report differs (the comparison is not vacuous).
    mean2, _ = _posterior_stats(belief.x0[0, 2].numpy(), belief.weights()[0, 2].numpy())
    assert np.abs(mean2 - ref_mean).max() > 0.3


def test_initial_effective_sample_size_is_high():
    ids = np.arange(10_630_100, 10_630_300)
    env, belief = make(ids, ["off"] * len(ids))
    ess = belief.ess() / belief.n
    # The worst cases are targets on a clip line with all reports outside the area (about 0.4).
    assert float(ess.min()) > 0.3 and float(ess.mean()) > 0.95
    assert float(ess.quantile(0.05)) > 0.9


# ---- calibration -----------------------------------------------------------------------------
def test_calibration_of_q_under_the_private_variant():
    """Detections among scanning steps match the global belief's mean q_t (binomial 95%).

    Seeds 10630000-10634999 (5000 missions, fixed before the first run), radio-aware greedy on
    its private view, radios RADIOS[seed % 5].
    """
    ids = np.arange(10_630_000, 10_635_000)
    total_q = variance = detections = steps = 0.0
    for a in range(0, len(ids), 500):
        b = ids[a:a + 500]
        env, belief = make(b, [RADIOS[i % 5] for i in b])
        while env.active.any():
            _, _, _, info = env.step(greedy(env, True))
            use = info["running"] & ~info["crash"] & info["scans"].any(1)
            q = belief.detection_probability(info["scans"], info["positions"],
                                             env.t).double().numpy()[use]
            total_q += q.sum()
            variance += (q * (1 - q)).sum()
            detections += info["detected"][use].sum()
            steps += use.sum()
            belief.update(info, env.t)
    assert steps > 50_000
    z = (detections - total_q) / math.sqrt(variance)
    print(f"private calibration: {int(detections)} detections, {total_q:.1f} predicted, z {z:.2f}")
    assert abs(z) <= 1.96


# ---- scripted policies use only what each drone holds -----------------------------------------
@pytest.mark.parametrize("name", ["b2_greedy", "b2_radio_greedy", "b3_transit", "b3_lookahead",
                                  "b3_miss_likelihood"])
def test_scripted_drone_ignores_reports_it_does_not_hold(name):
    """Radio off: shifting drones 1-2's reports never changes drone 0's actions."""
    make_policy = {"b2_greedy": lambda n: (lambda env: greedy(env, False)),
                   "b2_radio_greedy": lambda n: (lambda env: greedy(env, True)),
                   "b3_transit": cem.transit, "b3_lookahead": cem.lookahead,
                   "b3_miss_likelihood": cem.miss_likelihood}[name]
    ids = list(range(10_630_400, 10_630_406))
    runs = []
    for shift in (0.0, 6.0):
        env = VecSearch(ids, ["off"] * len(ids), difficulty="private")
        env.scenario.private_reports[:, 1:] += shift
        env.scenario.detectors[:] = 0.99
        policy, actions = make_policy(len(ids)), []
        for _ in range(60):
            a = policy(env)
            actions.append(a.copy())
            env.step(a)
        runs.append(np.array(actions))
    assert np.array_equal(runs[0][:, :, 0], runs[1][:, :, 0])
    assert not np.array_equal(runs[0][:, :, 1:], runs[1][:, :, 1:])


def test_report_view_uses_own_and_received_reports():
    ids = [10_630_500, 10_630_501]
    env = VecSearch(ids, ["off", "reliable"], difficulty="private")
    r = env.scenario.private_reports
    clip = lambda x: np.clip(x, REPORT_LOW, REPORT_HIGH)  # noqa: E731
    assert np.allclose(env.report_view(), clip(r))
    env.step(np.zeros((2, DRONES), int))
    assert np.allclose(env.report_view(received=False), clip(r))
    assert np.allclose(env.report_view()[0], clip(r[0]))                  # off: own only
    assert np.allclose(env.report_view()[1], clip(np.broadcast_to(r[1].mean(0), (3, 2))))
    fv = env.forecast_view()
    assert np.allclose(fv, np.clip(env.report_view() + env.estimated_drift[:, None] * env.t, 0, 42))


def test_rl_training_and_policy_run_on_the_private_variant():
    from algos.mappo import Config, Trainer
    t = Trainer(Config(method="mappo", device="cpu", missions=4, particles=64, budget=200,
                       difficulty="private", flags={"reward.expected_detection": True}))
    rows = t.train()
    assert rows and all(np.isfinite(r["kl"]) for r in rows)


# ---- standard and hard unchanged -------------------------------------------------------------
def test_standard_and_hard_scripted_outcomes_and_beliefs_match_commit_fff77cd():
    from tests._private_golden import fingerprint
    golden = json.loads((DATA / "standard_hard_fingerprint_fff77cd.json").read_text())
    assert fingerprint() == golden


def test_b4_and_g1_fingerprints_unchanged():
    from tests._g1_golden import fingerprint
    assert fingerprint() == json.loads((DATA / "b4_cpu_fingerprint_b3bd823.json").read_text())
    assert fingerprint({"reward.expected_detection": True}) == json.loads(
        (DATA / "g1_cpu_fingerprint_4c17303.json").read_text())
