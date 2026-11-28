"""G2: individual difference credit D_i = q - q^{-i}, per-drone reward, V(s, i) (EXP-003)."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from algos.critics import CentralCriticID
from algos.gae import gae
from algos.mappo import Config, Trainer, g1_step_q, g2_rewards, g2_step_d
from algos.rewards import expected_detection_terms
from belief.particles import ParticleBelief
from sim.constants import COST, DRONES
from tests._g1_golden import fingerprint

G1 = {"reward.expected_detection": True}
G2 = {"reward.expected_detection": True, "credit.individual": True}
DATA = Path(__file__).with_name("data")


def small(**kw):
    base = dict(device="cpu", missions=6, particles=128, budget=1000, minibatches=2, epochs=2,
                lr=1e-3, chunk=256)
    base.update(kw)
    return Config(**base)


# ---- flag off: parents unchanged -------------------------------------------------------------
def test_flag_off_reproduces_g1_and_b4_bit_for_bit():
    assert fingerprint(G1) == json.loads((DATA / "g1_cpu_fingerprint_4c17303.json").read_text())
    assert fingerprint() == json.loads((DATA / "b4_cpu_fingerprint_b3bd823.json").read_text())


def test_g2_requires_g1():
    with pytest.raises(ValueError, match="G1"):
        Config(flags={"credit.individual": True})


# ---- guide G2 properties of D_i ---------------------------------------------------------------
def _belief(n=50_000):
    from tests.test_belief import ESTIMATE, REPORT
    return ParticleBelief(REPORT, ESTIMATE, [4], n=n, dtype=torch.float64, resample=False)


def _d(belief, scans, z, crash=False, t=10):
    info = {"scans": np.array([scans]), "positions": z, "crash": np.array([crash])}
    q, c = g1_step_q(belief, info, t, "cpu")
    return q[0].double(), g2_step_d(belief, info, t, q, c)[0].double()


def test_non_scanning_drone_has_zero_credit():
    b = _belief()
    z = np.zeros((1, DRONES, 2))
    z[0] = [(21.0, 22.0), (14.0, 22.0), (30.0, 22.0)]
    q, d = _d(b, [True, False, True], z)
    assert float(d[1]) == 0.0 and float(d[0]) > 0 and float(d[2]) > 0


def test_identical_scans_split_the_overlap():
    b = _belief()
    z = np.zeros((1, DRONES, 2))
    z[:] = (21.0, 22.0)
    q_solo, d_solo = _d(b, [True, False, False], z)
    q, d = _d(b, [True, True, False], z)
    assert float(d_solo[0]) == pytest.approx(float(q_solo))       # alone: D = q
    assert float(d[0]) < float(d_solo[0]) and float(d[1]) < float(d_solo[0])
    assert float(d[0]) == pytest.approx(float(d[1]), rel=1e-9)
    assert float(d[0] + d[1]) < float(q)


def test_scan_on_searched_area_gives_near_zero_credit():
    b = _belief()
    z = np.zeros((1, DRONES, 2))
    z[:] = (21.0, 22.0)
    _, before = _d(b, [True, False, False], z)
    for _ in range(40):                                           # search the spot thoroughly
        b.apply_misses([0], [0], np.array([[21.0, 22.0]]), [10])
    _, after = _d(b, [True, False, False], z)
    assert float(after[0]) < 1e-3 * float(before[0]) + 1e-9


def test_moving_a_non_overlapping_teammate_leaves_credit_unchanged():
    b = _belief()
    z = np.zeros((1, DRONES, 2))
    z[0] = [(21.0, 22.0), (8.0, 8.0), (30.0, 30.0)]
    _, d1 = _d(b, [True, True, False], z)
    z2 = z.copy()
    z2[0, 1] = (34.0, 10.0)                                       # still far from drone 0
    _, d2 = _d(b, [True, True, False], z2)
    assert float(d1[0]) == pytest.approx(float(d2[0]), rel=1e-6)   # q is stored in float32
    z3 = z.copy()
    z3[0, 1] = (22.0, 22.0)                                       # now overlapping drone 0
    _, d3 = _d(b, [True, True, False], z3)
    assert float(d3[0]) < float(d1[0])


def test_crash_step_gives_zero_credit():
    b = _belief()
    z = np.zeros((1, DRONES, 2))
    z[:] = (21.0, 22.0)
    q, d = _d(b, [True, True, True], z, crash=True)
    assert float(q) == 0.0 and torch.equal(d, torch.zeros(DRONES, dtype=d.dtype))


# ---- rewards, critic, targets ------------------------------------------------------------------
def test_rewards_mix_team_and_individual_and_wi0_is_team():
    team = torch.tensor([[0.2], [-1.001]])
    d = torch.tensor([[[0.1, 0.0, 0.05]], [[0.0, 0.0, 0.0]]])
    mask = torch.ones(2, 1)
    r = g2_rewards(team, d, mask, 1.0, 0.5)
    assert torch.allclose(r[0, 0], torch.tensor([0.25, 0.2, 0.225]))
    r0 = g2_rewards(team, d, mask, 1.0, 0.0)
    assert torch.allclose(r0, team[..., None].expand(2, 1, DRONES))
    assert torch.equal(g2_rewards(team, d, torch.zeros(2, 1), 1.0, 1.0), torch.zeros(2, 1, DRONES))


def test_critic_with_drone_id_returns_one_value_per_drone_and_uses_the_id():
    from belief.render import CRITIC_CHANNELS
    from sim.constants import GRID
    torch.manual_seed(0)
    c = CentralCriticID()
    with torch.no_grad():                                          # make the ID matter visibly
        c.trunk.mlp[0].weight[:, -DRONES:] += torch.randn(c.trunk.mlp[0].weight.shape[0], DRONES)
    s = torch.rand(5, CRITIC_CHANNELS, GRID, GRID)
    v = c(s)
    assert v.shape == (5, DRONES)
    assert not torch.allclose(v[:, 0], v[:, 1])
    assert torch.allclose(c(s[:2]), v[:2], atol=1e-6)              # batch independent


def test_targets_are_per_drone_gae_of_the_g2_rewards():
    t = Trainer(small(flags=G2, missions=6, credit_w_individual=0.5))
    r = t.collect()
    t.targets(r)
    T, M = r.mask.shape
    terms = expected_detection_terms(r.q, r.crash, r.mask, t.cfg.gamma, COST)
    rew = (terms["reward"][..., None] + 0.5 * r.d) * r.mask[..., None]
    with torch.no_grad():
        v = t.norm.denorm(t.critic(r.state.flatten(0, 1)).view(T, M, DRONES))
    adv, ret = gae(rew, torch.cat([v, torch.zeros_like(v[:1])]),
                   terms["discount"][..., None].expand(T, M, DRONES),
                   r.done[..., None].expand(T, M, DRONES), t.cfg.lam,
                   r.mask[..., None].expand(T, M, DRONES))
    assert torch.allclose(r.adv, adv, atol=1e-6) and torch.allclose(r.ret, ret, atol=1e-6)
    assert torch.equal(r.weight, terms["survival"])
    assert float(r.d.abs().sum()) > 0
    # D is the difference of pre-update q's: it never exceeds q and is zero without a scan.
    assert bool((r.d <= r.q[..., None] + 1e-6).all())


def test_rollout_d_matches_replay_with_pre_update_weights():
    import copy
    from eval.splits import sample_train_ids
    from sim.env_core import VecSearch
    t = Trainer(small(flags=G2, missions=6))
    state = copy.deepcopy(t.rng.bit_generator.state)
    r = t.collect()
    rng = np.random.default_rng()
    rng.bit_generator.state = state
    ids = sample_train_ids(rng, t.cfg.missions)
    radios = [t.cfg.radios[k] for k in rng.integers(0, len(t.cfg.radios), t.cfg.missions)]
    env = VecSearch(ids, radios, terminate_on_detection=False)
    belief = ParticleBelief(env.report, env.estimated_drift, ids, n=t.cfg.particles)
    for k in range(r.mask.shape[0]):
        _, _, _, info = env.step(r.actions[k].numpy())
        m = r.mask[k] > 0
        q = belief.detection_probability(info["scans"], info["positions"], env.t).float()
        crash = torch.as_tensor(info["crash"])
        for i in range(DRONES):
            without = info["scans"].copy()
            without[:, i] = False
            qm = belief.detection_probability(without, info["positions"], env.t).float()
            expect = torch.where(crash, torch.zeros_like(q), q - qm)
            assert torch.allclose(r.d[k][m, i], expect[m], atol=1e-6)
        belief.update(info, env.t)


def test_g2_train_cli_end_to_end(tmp_path):
    from algos import train
    out = tmp_path / "g2"
    train.main(["--config", "configs/g2_individual_wi10.yaml", "--seed", "1", "--out", str(out),
                "--missions", "4", "--device", "cpu", "--budget", "500"])
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["flags"]["credit.individual"] and cfg["credit_w_individual"] == 1.0
    rows = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]
    assert all("d_mean" in r and r["adv_per_drone"] for r in rows)
