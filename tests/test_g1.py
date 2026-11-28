"""G1: expected-detection reward, survival discount, survival weights and budget (EXP-002)."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from algos.gae import gae
from algos.mappo import Config, Trainer
from algos.rewards import expected_detection_terms
from belief.particles import ParticleBelief
from sim.constants import COST, DRONES, RADIOS, SCAN
from sim.env_core import VecSearch
from tests._g1_golden import fingerprint

G1 = {"reward.expected_detection": True}


def small(**kw):
    base = dict(device="cpu", missions=6, particles=128, budget=1000, minibatches=2, epochs=2,
                lr=1e-3, chunk=256)
    base.update(kw)
    return Config(**base)


# ---- flag off: the parent configuration is unchanged ----------------------------------------
def test_flag_off_reproduces_b4_of_commit_b3bd823_bit_for_bit():
    """Golden values recorded with the EXP-001 code (b3bd823) before any G1 change."""
    golden = json.loads(Path(__file__).with_name("data").joinpath(
        "b4_cpu_fingerprint_b3bd823.json").read_text(encoding="utf-8"))
    assert fingerprint() == golden


def test_config_merges_partial_flags_and_g1_needs_mappo():
    c = Config(flags=G1)
    assert c.flags["reward.expected_detection"] and not c.flags["credit.individual"]
    assert set(c.flags) == set(Config().flags)
    with pytest.raises(ValueError, match="mappo"):
        Config(method="ippo", flags=G1)


# ---- reward, discount, survival -------------------------------------------------------------
def test_terms_crash_and_mask():
    q = torch.tensor([[0.2], [0.0], [0.5]])
    crash = torch.tensor([[0.0], [1.0], [0.0]])
    mask = torch.tensor([[1.0], [1.0], [0.0]])
    t = expected_detection_terms(q, crash, mask, 0.9, COST)
    assert torch.allclose(t["reward"][:, 0], torch.tensor([0.2 - COST, -COST - 1.0, 0.0]))
    assert torch.allclose(t["discount"][:2, 0], torch.tensor([0.9 * 0.8, 0.9]))
    assert torch.allclose(t["survival"][:2, 0], torch.tensor([1.0, 0.8]))


def test_product_of_discounts_is_gamma_power_times_survival():
    q = torch.tensor([0.1, 0.3, 0.0, 0.25, 0.6, 0.2])[:, None]
    t = expected_detection_terms(q, torch.zeros_like(q), torch.ones_like(q), 0.995, COST)
    for k in range(len(q)):
        prod = torch.prod(t["discount"][:k, 0]) if k else torch.tensor(1.0)
        assert float(prod) == pytest.approx(0.995 ** k * float(t["survival"][k, 0]), rel=1e-6)


def test_gae_matches_hand_computed_five_step_example():
    """Five steps, given q_t, values and lambda; checked against the explicit sums.

    gamma~ = 0.9 (1 - q); delta_t = r_t + gamma~_t V_{t+1} - V_t (done only at t = 4, timeout);
    A_t = sum_k (prod_{j=t}^{k-1} lam gamma~_j) delta_k.
    """
    q = torch.tensor([0.1, 0.2, 0.0, 0.5, 0.3], dtype=torch.float64)[:, None]
    t = expected_detection_terms(q, torch.zeros_like(q), torch.ones_like(q), 0.9, COST)
    v = torch.tensor([0.4, 0.3, 0.5, 0.2, 0.1, 0.7], dtype=torch.float64)[:, None]  # V_5 unused
    done = torch.tensor([0, 0, 0, 0, 1.0], dtype=torch.float64)[:, None]
    adv, ret = gae(t["reward"], v, t["discount"], done, 0.8)
    g = [0.9 * (1 - x) for x in (0.1, 0.2, 0.0, 0.5, 0.3)]
    r = [x - COST for x in (0.1, 0.2, 0.0, 0.5, 0.3)]
    V = [0.4, 0.3, 0.5, 0.2, 0.1]
    delta = [r[k] + (g[k] * V[k + 1] if k < 4 else 0.0) - V[k] for k in range(5)]
    for s in range(5):
        expect, w = 0.0, 1.0
        for k in range(s, 5):
            expect += w * delta[k]
            w *= 0.8 * g[k]
        assert float(adv[s, 0]) == pytest.approx(expect, abs=1e-12)
        assert float(ret[s, 0]) == pytest.approx(expect + V[s], abs=1e-12)
    # A worked number for the record: A_4 = r_4 - V_4 = 0.299 - 0.1.
    assert float(adv[4, 0]) == pytest.approx(0.199, abs=1e-12)


# ---- environment without termination on detection -------------------------------------------
def test_env_keeps_running_after_detection_and_keeps_first_time():
    ids = np.arange(10_000, 10_040)
    radios = [RADIOS[i % 5] for i in range(len(ids))]
    a, b = VecSearch(ids, radios), VecSearch(ids, radios, terminate_on_detection=False)
    scan = np.full((len(ids), DRONES), SCAN)
    first = np.full(len(ids), -1)
    for _ in range(100):
        _, _, da, ia = a.step(scan)
        _, _, db, ib = b.step(scan)
        newly = ib["detected"] & (first < 0)
        first[newly] = b.t
        assert not (db & ~ib["crash"] & (b.t < 100)).any()      # only crash or timeout end b
    assert (a.found == b.found).all()
    assert (a.time == b.time).all()                              # first detection time
    assert (b.time[b.found] == first[b.found]).all()
    assert b.found.any()


# ---- calibration of q_t in a G1 rollout -----------------------------------------------------
def test_q_is_calibrated_before_the_first_real_detection():
    """Belief that treats every scan as a miss is exact until the first real detection."""
    rng = np.random.default_rng(3)
    total_q = var = hits = 0.0
    for a in range(0, 600, 200):
        ids = np.arange(10_700_000 + a, 10_700_200 + a)
        env = VecSearch(ids, [RADIOS[i % 5] for i in range(len(ids))], terminate_on_detection=False)
        belief = ParticleBelief(env.report, env.estimated_drift, ids, n=1024)
        while env.active.any():
            act = rng.integers(0, 9, (len(ids), DRONES))
            act[rng.random((len(ids), DRONES)) < 0.5] = SCAN
            before = ~env.found
            _, _, _, info = env.step(act)
            use = info["running"] & ~info["crash"] & info["scans"].any(1) & before
            q = belief.detection_probability(info["scans"], info["positions"], env.t).double().numpy()
            total_q += q[use].sum()
            var += (q[use] * (1 - q[use])).sum()
            hits += info["detected"][use].sum()
            belief.update(info, env.t)
    assert hits > 100
    assert abs(hits - total_q) <= 1.96 * np.sqrt(var) + 1.0


# ---- trainer: survival weights and budget ---------------------------------------------------
def test_g1_rollout_runs_to_crash_or_timeout_and_budget_is_survival_weighted():
    t = Trainer(small(flags=G1, budget=600))
    r = t.collect()
    T = r.mask.shape[0]
    ended = r.mask.sum(0)
    assert ((ended == 100) | (r.crash.sum(0) > 0)).all()          # no stop on detection
    assert T == 100 or bool((r.crash.sum(0) > 0).all())
    s = expected_detection_terms(r.q, r.crash, r.mask, t.cfg.gamma, COST)["survival"]
    assert float(s[0].min()) == 1.0 and bool((s[1:] <= s[:-1] + 1e-7).all())
    rows = t.train()
    assert t.steps < t.steps_simulated
    assert rows[-1]["steps_simulated"] == t.steps_simulated
    assert t.steps >= t.cfg.budget


def test_unit_survival_weights_equal_the_unweighted_update():
    """With every weight 1 the weighted losses and advantage normalisation reduce to B4's."""
    torch.manual_seed(0)
    a, b = Trainer(small()), Trainer(small())
    b.actor.load_state_dict(a.actor.state_dict())
    b.critic.load_state_dict(a.critic.state_dict())
    r = a.collect()
    a.targets(r)
    torch.manual_seed(1)
    a.update(r)
    r.weight = torch.ones_like(r.mask)
    torch.manual_seed(1)
    b.update(r)
    for x, y in zip(a.params, b.params):
        assert torch.allclose(x, y, atol=1e-6)


def test_g1_checkpoint_resume_keeps_both_step_counters(tmp_path):
    t = Trainer(small(flags=G1, budget=400))
    t.train()
    t.save(tmp_path / "c.pt")
    u = Trainer(small(flags=G1, budget=400))
    u.load(tmp_path / "c.pt")
    assert u.steps == t.steps and u.steps_simulated == t.steps_simulated


def test_train_cli_runs_g1_config_end_to_end(tmp_path, capsys):
    """The real G1 config through algos.train: float budget steps, resume, done.json."""
    from algos import train
    out = tmp_path / "g1"
    args = ["--config", "configs/g1_expected_detection.yaml", "--seed", "1", "--out", str(out),
            "--missions", "4", "--device", "cpu", "--budget", "500"]
    train.main(args + ["--stop-after-updates", "1"])
    train.main(args)
    done = json.loads((out / "done.json").read_text())
    assert done["steps"] >= 500
    rows = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]
    assert all("steps_simulated" in r and r["steps_simulated"] > r["steps"] for r in rows)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["flags"]["reward.expected_detection"] is True
    assert "DONE" in capsys.readouterr().out
