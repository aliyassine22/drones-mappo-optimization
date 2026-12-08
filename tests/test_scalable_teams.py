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


@pytest.mark.parametrize("radio", ["scattered", "burst25", "reliable"])
def test_lossy_radio_local_beliefs_equal_own_scans_plus_delivered_records_with_five_drones(radio):
    """EXP-011 transfer path: with 5 drones and real deliveries, each drone's local belief equals
    an oracle built with apply_misses only, from its own scans plus the records delivered to it,
    each (src, stamp) applied once at the cell centre (independent of apply_records)."""
    from sim.constants import CENTERS
    ids, n = IDS[:3], 5
    env = VecSearch(ids, [radio] * len(ids), drones=n)
    belief = ParticleBelief.from_env(env, n=256, resample=False)
    oracle = ParticleBelief.from_env(env, n=256, resample=False)
    seen, delivered_total = set(), 0
    rng = np.random.default_rng(2)
    while env.active.any() and env.t < 40:
        _, _, _, info = env.step(rng.choice([0, 2, 4, 6, 8], (len(ids), n)))
        belief.update(info, env.t)
        rows, drones = np.nonzero(info["scans"])
        oracle.apply_misses(rows, 1 + drones, info["positions"][rows, drones, :2],
                            np.full(len(rows), env.t))
        d = info["delivered"]
        delivered_total += len(d.stamp)
        keep = []
        for k in range(len(d.stamp)):
            key = (int(d.mission[k]), int(d.dst[k]), int(d.src[k]), int(d.stamp[k]))
            if key not in seen:
                seen.add(key)
                keep.append(k)
        keep = np.array(keep, int)
        if len(keep):
            oracle.apply_misses(d.mission[keep], 1 + d.dst[keep], CENTERS[d.cell[keep]],
                                d.stamp[keep])
    assert delivered_total > 0 and max(k[1] for k in seen) >= 3      # drones 3+ receive records
    assert torch.allclose(belief.weights()[:, 1:], oracle.weights()[:, 1:], atol=1e-6)


def test_pooled_channels_are_mean_and_max_of_local_beliefs_and_extra_reports_differ():
    env = VecSearch(IDS, ["scattered"] * len(IDS), drones=4)
    env.step(np.full((len(IDS), 4), 8))
    belief = ParticleBelief.from_env(env, n=256)
    g = grids(belief, env.t)
    state = critic_obs_pooled(env.flight.pos, env.t, belief, g)
    assert torch.equal(state[:, 0], g[:, 0])
    assert torch.allclose(state[:, 1], g[:, 1:].mean(1)) and torch.equal(state[:, 2], g[:, 1:].amax(1))
    s = make_scenario(IDS, private=True, drones=5)
    assert not np.allclose(s.private_reports[:, 3], s.private_reports[:, 0])
    assert not np.allclose(s.private_reports[:, 4], s.private_reports[:, 3])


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


def _transfer_case(tmp_path, n, learned, refs, done=True):
    """Write a fake EXP-011 layout for team size n: learned (4, radios, missions) capped times,
    refs {policy: (radios, missions)}."""
    for s in range(4):
        d = tmp_path / f"n{n}" / "g1t_noid" / f"seed{s}"
        _fake_eval(d / "eval_validation_sampled.npz", n, learned[s], seed=s, sha=f"s{s}")
        if done:
            (d / "done.json").write_text(json.dumps({"final_sha256": f"s{s}"}), encoding="utf-8")
    for p, v in refs.items():
        _fake_eval(tmp_path / f"n{n}" / "scripted" / f"eval_validation_{p}.npz", n, v)


def test_exp011_transfer_rule(tmp_path):
    from experiments import exp011_transfer as tr
    rng = np.random.default_rng(0)
    m = 300
    base = rng.uniform(10, 30, (5, m))
    worse = {"b1_sweep": base + 5, "b2_greedy": base, "b2_radio_greedy": base + 2}
    # n2: clearly better than the best reference (b2_greedy here) on every seed -> transfers.
    _transfer_case(tmp_path, 2, np.stack([base - 3] * 4), worse)
    # n3: better than B2r but not than the best reference -> does not transfer.
    _transfer_case(tmp_path, 3, np.stack([base + 1] * 4), worse)
    # n4: mean below 0 but the interval crosses 0 (tiny noisy gain) -> does not transfer.
    noise = rng.normal(0, 15, (5, m))
    noise -= noise.mean()                       # mean gain exactly 0.1 s, standard error about 0.4 s
    _transfer_case(tmp_path, 4, np.stack([base - 0.1 + noise] * 4), worse)
    # n5: large mean gain, but one seed is worse than the reference -> does not transfer.
    seeds5 = np.stack([base - 4, base - 4, base - 4, base + 1])
    _transfer_case(tmp_path, 5, seeds5, worse)
    s = tr.summarise(tmp_path, [2, 3, 4, 5], [0, 1, 2, 3], "sampled", resamples=500)
    assert all(s[n]["best_reference"] == "b2_greedy" for n in (2, 3, 4, 5))
    assert s[2]["transfers"] and s[2]["references"]["b2_greedy"]["seeds_better"] == 4
    assert not s[3]["transfers"] and s[3]["references"]["b2_radio_greedy"]["diff"] < 0
    r4 = s[4]["references"]["b2_greedy"]
    assert r4["diff"] < 0 and r4["low"] < 0 < r4["high"] and r4["seeds_better"] == 4
    assert not s[4]["transfers"]
    r5 = s[5]["references"]["b2_greedy"]
    assert r5["high"] < 0 and r5["seeds_better"] == 3 and not s[5]["transfers"]
    assert "| 2 |" in tr.table(s, "sampled", [0, 1, 2, 3])


def test_exp011_transfer_refuses_bad_inputs(tmp_path):
    from experiments import exp011_transfer as tr
    rng = np.random.default_rng(1)
    base = rng.uniform(10, 30, (5, 50))
    refs = {p: base for p in tr.REFERENCES}
    _transfer_case(tmp_path, 4, np.stack([base] * 4), refs)
    _fake_eval(tmp_path / "n4" / "scripted" / "eval_validation_b1_sweep.npz", 3, base)
    with pytest.raises(SystemExit, match="drones"):
        tr.summarise(tmp_path, [4], [0, 1, 2, 3], "sampled", resamples=100)
    _transfer_case(tmp_path, 2, np.stack([base] * 4), refs)
    (tmp_path / "n2" / "g1t_noid" / "seed1" / "done.json").write_text(
        json.dumps({"final_sha256": "other"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="done.json"):
        tr.summarise(tmp_path, [2], [0, 1, 2, 3], "sampled", resamples=100)
    _transfer_case(tmp_path, 5, np.stack([base] * 4), refs, done=False)
    with pytest.raises(SystemExit, match="done.json missing"):
        tr.summarise(tmp_path, [5], [0, 1, 2, 3], "sampled", resamples=100)


def test_modal_transfer_copies_done_json():
    text = open("cloud/modal_runs.py", encoding="utf-8").read()
    body = text[text.index("def eval_transfer"):text.index("def status")]
    assert '"done.json"' in body


def test_compare_table_names_the_team_size_only_when_not_three():
    st = {"split": "validation", "id_first": 0, "id_last": 9, "missions": 10, "physics": "fast",
          "difficulty": "standard", "actions": "sampled", "full_split": True}
    s = {"setting": st, "radios": list(RADIOS), "git_commits": [], "devices": ["cpu"],
         "methods": {}, "scripted": {}, "differences": {}, "scripted_vs_baseline": {},
         "bootstrap": {"resamples": 10, "seed": 0}, "diagnostics": {}}
    assert "drones" not in compare.table(s, "b4").splitlines()[0]
    s["setting"] = {**st, "drones": 5}
    assert compare.table(s, "b4").splitlines()[0].endswith("actions sampled, 5 drones)")


def test_exp011_transfer_refuses_other_seed_sets(tmp_path):
    from experiments import exp011_transfer as tr
    with pytest.raises(SystemExit, match="pre-registers seeds"):
        tr.main(["--root", str(tmp_path), "--sizes", "2", "--seeds", "0", "1", "2"])


# ---- owed before EXP-012 (Gate S0 QA notes 4-5; EXP-011 QA note 9) -------------------------
ID_FREE_ONLY = {"actor.no_drone_id": True, "critic.pooled": True}


@pytest.mark.parametrize("flags", [ID_FREE_ONLY, SCALABLE], ids=["unweighted", "survival_weighted"])
def test_ppo_terms_and_diagnostics_are_per_drone_step_means_with_five_drones(flags):
    """M03-M05: with 5 drones the policy and entropy terms and the KL, clip-fraction and entropy
    diagnostics are means over (steps x 5 drones), checked against an independent reference
    (one epoch, one minibatch, no gradient clipping, perturbed old log-probabilities so that the
    ratio, the KL and the clipping are not trivial)."""
    torch.manual_seed(0)
    cfg = Config(device="cpu", missions=3, particles=64, budget=10_000, minibatches=1, epochs=1,
                 chunk=97, max_grad_norm=1e9, gamma=1.0 if "reward.time_aligned" in flags else 0.99,
                 drones=5, flags=flags)
    tr = Trainer(cfg)
    r = tr.collect()
    tr.targets(r)
    r.logp = r.logp + 0.3 * torch.randn_like(r.logp)
    ent_coef = cfg.entropy_start + (cfg.entropy_end - cfg.entropy_start) * min(1.0, tr.progress)
    tr.opt.step = lambda: None                       # keep the parameters; read the gradients
    stats = tr.update(r)
    got = [p.grad.clone() for p in tr.actor.parameters()]

    alive = (r.mask.flatten() > 0).nonzero().squeeze(-1)
    adv = r.adv.flatten(0, 1)[alive]
    w = None
    if getattr(r, "weight", None) is not None:
        w = r.weight.flatten()[alive]
        w = w / w.mean()
        m = (w[:, None] * adv).sum() / (w.sum() * adv.shape[1])
        v = (w[:, None] * (adv - m) ** 2).sum() / (w.sum() * adv.shape[1])
        adv = (adv - m) / (v.sqrt() + 1e-8)
    else:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    assert adv.shape[1] == 5
    for p in tr.actor.parameters():
        p.grad = None
    dist = torch.distributions.Categorical(logits=tr.actor(r.obs.flatten(0, 1)[alive]))
    logratio = dist.log_prob(r.actions.flatten(0, 1)[alive]) - r.logp.flatten(0, 1)[alive]
    ratio = logratio.exp()
    surr = torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv)
    ww = torch.ones(len(alive)) if w is None else w
    loss = -(ww[:, None] * surr).mean() - ent_coef * (ww[:, None] * dist.entropy()).mean()
    loss.backward()
    for g, p in zip(got, tr.actor.parameters()):
        assert torch.allclose(g, p.grad, rtol=1e-4, atol=1e-7)
    with torch.no_grad():
        assert stats["kl"] == pytest.approx(float(((ratio - 1) - logratio).mean()), rel=1e-4)
        assert stats["clipfrac"] == pytest.approx(
            float(((ratio - 1).abs() > cfg.clip).float().mean()), rel=1e-4)
        assert stats["entropy"] == pytest.approx(float(dist.entropy().mean()), rel=1e-4)
    assert 0 < stats["clipfrac"] < 1 and stats["kl"] > 0


def test_private_reports_are_delivered_to_the_right_viewer_with_five_drones():
    """M07: in the private variant with 5 drones, a delivered report (mission, dst, src) multiplies
    only viewer 1 + dst of that mission by N(r_src; x0, sigma^2 I), once; computed here directly
    on the particle arrays."""
    from types import SimpleNamespace
    ids, n = IDS[:3], 5
    env = VecSearch(ids, ["reliable"] * len(ids), difficulty="private", drones=n)
    belief = ParticleBelief.from_env(env, n=128, resample=False)
    assert belief.viewers == n + 1
    before = belief.logw.view(len(ids), n + 1, -1).clone()
    x0 = belief.x0.view(len(ids), n + 1, -1, 2)
    events = [(0, 4, 1), (1, 3, 4), (2, 0, 3), (2, 0, 3), (1, 2, 2)]   # duplicate; own report
    mission, dst, src = (np.array(k) for k in zip(*events))
    belief.apply_reports(SimpleNamespace(mission=mission, dst=dst, src=src))
    after = belief.logw.view(len(ids), n + 1, -1)
    expected = before.clone()
    for i, d, s in {(0, 4, 1), (1, 3, 4), (2, 0, 3)}:
        lw = expected[i, 1 + d] - ((x0[i, 1 + d] - belief.reports[i, s]) ** 2).sum(-1) / (
            2 * belief.sigma ** 2)
        expected[i, 1 + d] = lw - torch.logsumexp(lw, -1)
    assert torch.allclose(after, expected, atol=1e-5)
    changed = {(i, v) for i in range(len(ids)) for v in range(n + 1)
               if not torch.allclose(after[i, v], before[i, v])}
    assert changed == {(0, 5), (1, 4), (2, 1)}


def test_resampling_of_a_drones_belief_ignores_the_other_drones_with_five_drones():
    """Gate S0 QA note 5: with resampling on and the radio off, drone 2's belief (viewer 3) is
    identical whatever the other four drones do, and it was resampled at least once."""
    ids = IDS[:3]
    outs = []
    for other in (0, 4):
        # missions must not end when another drone detects, or the update count would differ
        env = VecSearch(ids, ["off"] * len(ids), terminate_on_detection=False, drones=5)
        # a high threshold makes resampling happen within a short test (own scans are few)
        belief = ParticleBelief.from_env(env, n=128, ess_fraction=0.95)
        rng = np.random.default_rng(3)
        while env.t < 80:
            act = np.full((len(ids), 5), other)
            act[:, 2] = rng.choice([0, 2, 4, 6, 8], len(ids))
            _, _, _, info = env.step(act)
            belief.update(info, env.t)
        assert sum(e.viewer == 3 for e in belief.resample_log) >= 2
        outs.append((belief.x0[:, 3].clone(), belief.weights()[:, 3].clone()))
    assert torch.equal(outs[0][0], outs[1][0])
    assert torch.allclose(outs[0][1], outs[1][1], atol=1e-7)


def test_exp011_descriptive_table(tmp_path):
    """EXP-011 QA note 7: the descriptive table reads team size 3 from the run directories and
    other sizes from n<k>/, uses eval.compare's duplicate rate (duplicate scans / searches per
    radio) and refuses an evaluation with the wrong team size."""
    from eval.rl_eval import write_results
    from eval.run_matrix import Outcome
    from experiments import exp011_descriptive as ed
    m = 4

    def write(d, n, dup, searches):
        z = np.zeros(m, int)
        results = {radio: Outcome(np.arange(20_000_000, 20_000_000 + m), [radio] * m,
                                  np.ones(m, bool), z.astype(bool), z, z, z,
                                  np.full(m, searches), z, z, z, np.full(m, dup))
                   for radio in RADIOS}
        header = {"split": "validation", "full_split": True, "drones": n, "actions": "sampled"}
        write_results(d, "eval_validation_sampled", results, header)

    for n in (2, 3, 4, 5, 6):
        for s in range(4):
            d = tmp_path / ("g1t_noid" if n == 3 else f"n{n}/g1t_noid") / f"seed{s}"
            d.mkdir(parents=True)
            write(d, n, dup=n, searches=10)
    text = ed.table(tmp_path)
    rows = {int(r.split("|")[1]): [c.strip() for c in r.split("|")[2:-1]]
            for r in text.splitlines() if r.startswith("| ") and r.split("|")[1].strip().isdigit()}
    assert sorted(rows) == [2, 3, 4, 5, 6]
    assert all(rows[n][2] == f"{n / 10:.3f}" for n in rows)          # duplicate rate = n / 10
    assert all(rows[n][1] == "1.000" for n in rows)                  # detection
    bad = tmp_path / "n4/g1t_noid/seed0"
    for f in bad.iterdir():
        f.unlink()
    write(bad, 5, dup=1, searches=10)
    with pytest.raises(SystemExit, match="4 drones"):
        ed.table(tmp_path)
