"""Scalable teams, Gate S0 (docs/SCALABLE_TEAMS_PLAN.md, D-021).

The original 3-drone task must be unchanged (also checked across commits on one machine by
experiments/s0_equivalence.py); other team sizes must be nested in it, keep the radio and belief
rules, and never leak information; the size-free networks must not depend on drone order.
"""
import json

import numpy as np
import pytest
import torch

from algos.critics import Actor, CentralCritic
from algos.mappo import ActorPolicy, Config, Trainer
from algos.scalable import IdFreeActor, PooledCritic
from baselines import cem_policies as cem
from baselines.scripted import Sweep
from belief.particles import ParticleBelief
from belief.render import (ACTOR_CHANNELS, POOLED_CRITIC_CHANNELS, actor_obs, critic_obs_pooled,
                           grids)
from eval import compare, rl_eval, scripted_eval
from eval.run_matrix import run_crossed
from eval.splits import split_ids
from sim import team
from sim.constants import DRONES, LINKS, LOSS, RADIOS, STARTS
from sim.env_core import VecSearch
from sim.radio import radio_trace
from sim.scenario import make_scenario

IDS = split_ids("validation")[:6]
SIZES = (1, 2, 3, 4, 5, 6, 8)
G1T = {"reward.expected_detection": True, "reward.time_aligned": True}
SCALABLE = {**G1T, "actor.no_drone_id": True, "critic.pooled": True}


# ---- team rules ---------------------------------------------------------------------------
def test_team_rules_reproduce_the_original_team_and_refuse_bad_sizes():
    assert np.array_equal(team.starts(3), STARTS)
    assert team.links(3) == LINKS
    for bad in (0, 9, 2.5, -1):
        with pytest.raises(ValueError):
            team.check(bad)


@pytest.mark.parametrize("n", SIZES)
def test_starts_are_inside_the_area_on_one_line(n):
    s = team.starts(n)
    assert s.shape == (n, 3)
    assert np.all(s[:, 0] >= 3 - 1e-9) and np.all(s[:, 0] <= 39 + 1e-9)
    assert np.all(s[:, 1] == 8.0) and np.allclose(s.mean(0)[0], 21.0)
    assert len(team.links(n)) == n * (n - 1)


# ---- nested scenarios and radio -------------------------------------------------------------
@pytest.mark.parametrize("private", [False, True])
def test_scenarios_are_nested_across_team_sizes(private):
    base = make_scenario(IDS, private=private)
    big = make_scenario(IDS, private=private, drones=6)
    for n in SIZES[:-1]:
        s = make_scenario(IDS, private=private, drones=n)
        for k in ("target0", "drift", "estimated_drift"):
            assert np.array_equal(getattr(s, k), getattr(base, k))
        assert np.array_equal(s.report, base.report, equal_nan=True)
        assert s.detectors.shape == (100, len(IDS), n)
        m = min(n, DRONES)
        assert np.array_equal(s.detectors[:, :, :m], base.detectors[:, :, :m])
        assert np.array_equal(s.detectors, big.detectors[:, :, :n])
        if private:
            assert np.array_equal(s.private_reports, big.private_reports[:, :n])
    # The extra drones' draws are not copies of the original ones.
    assert not np.array_equal(big.detectors[:, :, 3], big.detectors[:, :, 0])


@pytest.mark.parametrize("kind", RADIOS)
def test_radio_traces_are_nested_and_keep_the_loss_rule(kind):
    seed = int(IDS[0])
    base = radio_trace(seed, kind)
    t5, t6 = radio_trace(seed, kind, 5), radio_trace(seed, kind, 6)
    links5, links6 = team.links(5), team.links(6)
    expected = {"reliable": 0, "off": 100}.get(kind, LOSS)
    assert np.all(t6.sum(0) == expected)
    for k, link in enumerate(links5):
        assert np.array_equal(t5[:, k], t6[:, links6.index(link)])
        if max(link) < DRONES:
            assert np.array_equal(t5[:, k], base[:, LINKS.index(link)])
    assert np.array_equal(radio_trace(seed, kind, 2), base[:, [LINKS.index((0, 1)),
                                                               LINKS.index((1, 0))]])


def test_default_team_size_is_the_original_environment():
    radios = list(RADIOS) + ["burst5"]
    a, b = VecSearch(IDS, radios), VecSearch(IDS, radios, drones=3)
    rng = np.random.default_rng(0)
    while a.active.any():
        act = rng.integers(0, 9, (len(IDS), 3))
        oa, ra, da, _ = a.step(act)
        ob, rb, db, _ = b.step(act)
        assert np.array_equal(ra, rb) and np.array_equal(da, db)
        for k in oa:
            assert np.array_equal(oa[k], ob[k])


@pytest.mark.parametrize("n", (1, 2, 5))
def test_environment_shapes_and_private_variant_for_other_sizes(n):
    for difficulty in ("standard", "private"):
        env = VecSearch(IDS, ["scattered"] * len(IDS), difficulty=difficulty, drones=n)
        assert env.flight.pos.shape == (len(IDS), n, 3)
        assert np.array_equal(env.flight.pos[0], team.starts(n))
        obs, _, _, info = env.step(np.full((len(IDS), n), 8))
        assert obs["own"].shape[1] == n and info["link_up"].shape == (len(IDS), n, n)


def test_drone_moves_do_not_depend_on_team_size():
    """Drone 0 makes the same moves in a 2- and a 5-drone team under the same commands (north and
    south, away from the geofence; the starts themselves depend on the team size)."""
    a, b = VecSearch(IDS, ["off"] * len(IDS), drones=2), VecSearch(IDS, ["off"] * len(IDS), drones=5)
    a0, b0 = a.flight.pos[:, 0].copy(), b.flight.pos[:, 0].copy()
    for t in range(20):
        a.step(np.full((len(IDS), 2), 2 if t % 2 else 6))
        b.step(np.full((len(IDS), 5), 2 if t % 2 else 6))
        assert np.allclose(a.flight.pos[:, 0] - a0, b.flight.pos[:, 0] - b0, atol=1e-12)


# ---- beliefs ------------------------------------------------------------------------------
def test_belief_viewers_and_product_formula_for_five_drones():
    env = VecSearch(IDS, ["reliable"] * len(IDS), drones=5)
    belief = ParticleBelief.from_env(env, n=256)
    assert belief.viewers == 6 and grids(belief, 0).shape == (len(IDS), 6, 14, 14)
    scans = np.ones((len(IDS), 5), bool)
    pos = env.flight.pos.copy()
    pos[:, :, 1] = 20.0
    q = belief.detection_probability(scans, pos, 3).numpy()
    p = belief.positions(3)[:, 0].numpy()
    w = belief.weights()[:, 0].numpy()
    hit = np.linalg.norm(p[:, None] - pos[:, :, None, :2], axis=-1) <= belief.radius
    expected = (w * (1 - np.prod(np.where(hit, 0.25, 1.0), axis=1))).sum(-1)
    assert np.allclose(q, expected, atol=1e-6)


def test_radio_off_local_belief_uses_only_own_scans_with_five_drones():
    """Information rule at another team size: with the radio off, drone 2's local belief equals
    a belief updated with drone 2's own scans only; changing the other drones' actions does not
    change it."""
    ids = IDS[:3]
    outs = []
    for other in (0, 4):
        env = VecSearch(ids, ["off"] * len(ids), drones=5)
        belief = ParticleBelief.from_env(env, n=256, resample=False)
        own = ParticleBelief.from_env(env, n=256, resample=False)
        rng = np.random.default_rng(1)
        while env.active.any() and env.t < 30:
            act = np.full((len(ids), 5), other)
            act[:, 2] = rng.choice([0, 2, 8], len(ids))
            _, _, _, info = env.step(act)
            belief.update(info, env.t)
            m = np.nonzero(info["scans"][:, 2])[0]
            own.apply_misses(m, np.full(len(m), 3), info["positions"][m, 2, :2],
                             np.full(len(m), env.t))
        assert torch.allclose(belief.weights()[:, 3], own.weights()[:, 3], atol=1e-6)
        outs.append(belief.weights()[:, 3])
    assert torch.allclose(outs[0], outs[1], atol=1e-6)


# ---- networks -----------------------------------------------------------------------------
@pytest.mark.parametrize("n", (1, 2, 3, 6))
def test_id_free_actor_is_permutation_equivariant_and_per_drone(n):
    torch.manual_seed(0)
    actor = IdFreeActor()
    obs = torch.rand(4, n, ACTOR_CHANNELS, 14, 14)
    perm = torch.randperm(n)
    out = actor(obs)
    assert out.shape == (4, n, 9)
    assert torch.allclose(actor(obs[:, perm]), out[:, perm], atol=1e-6)
    # Drone 0's logits depend only on drone 0's observation, whatever the team size.
    assert torch.allclose(actor(obs[:, :1])[:, 0], out[:, 0], atol=1e-6)


def test_pooled_critic_input_is_fixed_width_and_order_free():
    for n in (2, 3, 6):
        env = VecSearch(IDS, ["scattered"] * len(IDS), drones=n)
        env.step(np.full((len(IDS), n), 8))
        belief = ParticleBelief.from_env(env, n=256)
        g = grids(belief, env.t)
        state = critic_obs_pooled(env.flight.pos, env.t, belief, g)
        assert state.shape == (len(IDS), POOLED_CRITIC_CHANNELS, 14, 14)
        assert torch.allclose(state[:, 3].sum((-1, -2)), torch.full((len(IDS),), float(n)))
        perm = np.random.default_rng(n).permutation(n)
        g_perm = torch.cat([g[:, :1], g[:, 1:][:, perm]], 1)
        state_perm = critic_obs_pooled(env.flight.pos[:, perm], env.t, belief, g_perm)
        assert torch.equal(state, state_perm)
        torch.manual_seed(0)
        critic = PooledCritic()
        assert critic(state).shape == (len(IDS),)


# ---- trainer ------------------------------------------------------------------------------
def test_config_refuses_unsupported_combinations():
    with pytest.raises(ValueError, match="size-free"):
        Config(drones=4, flags={"actor.no_drone_id": True})
    with pytest.raises(ValueError, match="size-free"):
        Config(drones=2)
    with pytest.raises(ValueError, match="mappo"):
        Config(method="coma", flags={"actor.no_drone_id": True})
    with pytest.raises(ValueError, match="G2"):
        Config(credit_w_individual=0.5, flags={"reward.expected_detection": True,
                                               "credit.individual": True, "critic.pooled": True})
    with pytest.raises(ValueError):
        Config(drones=9, flags=SCALABLE)


def test_flags_off_build_the_original_networks_and_flags_on_the_new_ones():
    t = Trainer(Config(device="cpu", particles=64, missions=2))
    assert type(t.actor) is Actor and type(t.critic) is CentralCritic and t.drones == 3
    t = Trainer(Config(device="cpu", particles=64, missions=2, gamma=1.0,
                       flags={**G1T, "actor.no_drone_id": True}))
    assert type(t.actor) is IdFreeActor and type(t.critic) is CentralCritic
    t = Trainer(Config(device="cpu", particles=64, missions=2, gamma=1.0, flags=SCALABLE))
    assert type(t.actor) is IdFreeActor and type(t.critic) is PooledCritic


@pytest.mark.parametrize("n", (2, 5))
def test_size_free_training_runs_for_other_team_sizes(n):
    cfg = Config(device="cpu", missions=4, particles=128, budget=500, minibatches=2, epochs=1,
                 chunk=256, gamma=1.0, drones=n, flags=SCALABLE)
    tr = Trainer(cfg)
    rows = tr.train()
    assert rows and all(np.isfinite(r["kl"]) and np.isfinite(r["v_loss"]) for r in rows)
    r = tr.collect()
    assert r.obs.shape[2] == n and r.actions.shape[-1] == n
    tr.targets(r)
    assert r.adv.shape[-1] == n and float(r.ret.max()) <= 1e-6


# ---- evaluation ---------------------------------------------------------------------------
def _checkpoint(tmp_path, flags) -> str:
    actor = IdFreeActor() if flags.get("actor.no_drone_id") else Actor()
    path = tmp_path / "final.pt"
    torch.save({"actor": actor.state_dict(), "cfg": {"flags": flags}}, path)
    return str(path)


def test_load_actor_refuses_id_actors_for_other_team_sizes(tmp_path):
    ckpt = _checkpoint(tmp_path, G1T)
    assert type(rl_eval.load_actor(ckpt)) is Actor
    with pytest.raises(SystemExit, match="drone ID"):
        rl_eval.load_actor(ckpt, drones=4)
    ckpt = _checkpoint(tmp_path, {**G1T, "actor.no_drone_id": True})
    assert type(rl_eval.load_actor(ckpt, drones=4)) is IdFreeActor


def test_id_free_actor_evaluates_at_any_team_size():
    torch.manual_seed(0)
    actor = IdFreeActor().eval()
    for n in (2, 4):
        res = run_crossed(IDS[:2], lambda m: ActorPolicy(actor, m, particles=128, greedy=False),
                          batch=2, drones=n)
        assert set(res) == set(RADIOS) and res["reliable"].found.shape == (2,)


def test_rl_eval_writes_the_team_size_into_header_and_ledger(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    flags = {**G1T, "actor.no_drone_id": True}
    cfg = {"method": "mappo", "seed": 0, "difficulty": "standard", "particles": 64, "flags": flags,
           "drones": 3}
    (run / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    torch.save({"actor": IdFreeActor().state_dict(), "cfg": cfg}, run / "final.pt")
    ledger_path = tmp_path / "ledger.jsonl"
    monkeypatch.setenv("DRONE_EVAL_LEDGER", str(ledger_path))
    rl_eval.main([str(run), "--split", "validation", "--actions", "sampled", "--device", "cpu",
                  "--limit", "2", "--batch", "2", "--drones", "4"])
    header = json.loads((run / "eval_validation_sampled.json").read_text(encoding="utf-8"))["header"]
    assert header["drones"] == 4 and header["train_drones"] == 3
    rows = [json.loads(x) for x in ledger_path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["drones"] == 4


def test_scripted_references_for_other_team_sizes(tmp_path, monkeypatch):
    monkeypatch.setenv("DRONE_EVAL_LEDGER", str(tmp_path / "ledger.jsonl"))
    with pytest.raises(SystemExit, match="3 drones"):
        scripted_eval.evaluate_policy("b3_transit", "validation", tmp_path, limit=2, drones=4)
    doc = scripted_eval.evaluate_policy("b1_sweep", "validation", tmp_path, limit=2, batch=2,
                                        drones=4)
    assert doc["header"]["drones"] == 4
    env = VecSearch(IDS, ["reliable"] * len(IDS), drones=4)
    for policy in (cem.transit(len(IDS)), cem.lookahead(len(IDS)), cem.miss_likelihood(len(IDS)),
                   cem.fixed_scan(len(IDS))):
        with pytest.raises(ValueError, match="3 drones"):
            policy(env)


def test_sweep_route_of_three_drones_is_the_original():
    old = np.array([[(x + 14 * a, y) for iy, y in enumerate((8, 13, 18, 23, 28, 33, 38))
                     for x in ((3, 8, 12) if iy % 2 == 0 else (12, 8, 3))] for a in range(3)])
    assert np.array_equal(Sweep.make_route(3), old)
    route = Sweep.make_route(6)
    assert route.shape == (6, 21, 2) and route[:, :, 0].max() < 42 and route[:, :, 0].min() > 0


def test_compare_treats_missing_team_size_as_three_and_refuses_mixing():
    ids, radios = np.arange(3), np.array(RADIOS)
    a = {"ids": ids, "radios": radios}
    old = ("old", {"split": "validation"}, a)
    three = ("three", {"split": "validation", "drones": 3}, a)
    four = ("four", {"split": "validation", "drones": 4}, a)
    compare.check_same([old, three], compare.MATCH)
    with pytest.raises(compare.CompareError, match="drones"):
        compare.check_same([old, four], compare.MATCH)
    assert compare.LABEL_FLAGS["g1t_noid"] == ("reward.expected_detection", "reward.time_aligned",
                                               "actor.no_drone_id")
    assert compare.LATER_FIELDS["drones"] == 3


# ---- EXP-011 transfer table -----------------------------------------------------------------
def _fake_eval(path, n, capped, seed=None, actions="sampled", sha="x"):
    from eval.rl_eval import write_results
    from eval.run_matrix import Outcome
    m = capped.shape[1]
    results = {}
    for k, radio in enumerate(RADIOS):
        z = np.zeros(m, int)
        results[radio] = Outcome(np.arange(20_000_000, 20_000_000 + m), [radio] * m,
                                 capped[k] < 50, z.astype(bool), (capped[k] * 2).astype(int), z, z,
                                 z, z, z, z, z)
    header = {"split": "validation", "full_split": True, "drones": n, "actions": actions,
              "seed": seed, "checkpoint_sha256": sha}
    write_results(path.parent, path.stem, results, header)


def test_exp011_transfer_rule(tmp_path):
    from experiments import exp011_transfer as tr
    rng = np.random.default_rng(0)
    m = 200
    for n, learned_offset in ((2, -3.0), (4, +1.0)):
        base = rng.uniform(10, 30, (5, m))
        for s in range(4):
            d = tmp_path / f"n{n}" / "g1t_noid" / f"seed{s}"
            _fake_eval(d / "eval_validation_sampled.npz", n, base + learned_offset, seed=s, sha=f"s{s}")
            (d / "done.json").write_text(json.dumps({"final_sha256": f"s{s}"}), encoding="utf-8")
        for p in tr.REFERENCES:
            _fake_eval(tmp_path / f"n{n}" / "scripted" / f"eval_validation_{p}.npz", n, base)
    s = tr.summarise(tmp_path, [2, 4], [0, 1, 2, 3], "sampled", resamples=500)
    assert s[2]["transfers"] and not s[4]["transfers"]
    assert s[2]["references"]["b2_radio_greedy"]["seeds_better"] == 4
    assert "| 2 |" in tr.table(s, "sampled", [0, 1, 2, 3])
    # A team-size mismatch is refused.
    _fake_eval(tmp_path / "n4" / "scripted" / "eval_validation_b1_sweep.npz", 3, base)
    with pytest.raises(SystemExit, match="drones"):
        tr.summarise(tmp_path, [4], [0, 1, 2, 3], "sampled", resamples=100)
    # A checkpoint that does not match done.json is refused.
    (tmp_path / "n2" / "g1t_noid" / "seed1" / "done.json").write_text(
        json.dumps({"final_sha256": "other"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="done.json"):
        tr.summarise(tmp_path, [2], [0, 1, 2, 3], "sampled", resamples=100)


def test_compare_table_names_the_team_size_only_when_not_three():
    st = {"split": "validation", "id_first": 0, "id_last": 9, "missions": 10, "physics": "fast",
          "difficulty": "standard", "actions": "sampled", "full_split": True}
    s = {"setting": st, "radios": list(RADIOS), "git_commits": [], "devices": ["cpu"],
         "methods": {}, "scripted": {}, "differences": {}, "scripted_vs_baseline": {},
         "bootstrap": {"resamples": 10, "seed": 0}, "diagnostics": {}}
    assert "drones" not in compare.table(s, "b4").splitlines()[0]
    s["setting"] = {**st, "drones": 5}
    assert compare.table(s, "b4").splitlines()[0].endswith("actions sampled, 5 drones)")
