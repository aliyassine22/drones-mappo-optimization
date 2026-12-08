"""EXP-012 infrastructure, Gate S2: map size as a parameter (docs/SCALABLE_TEAMS_PLAN.md, D-027).

The 42 m map must be the original task exactly (also checked across commits on one machine by
experiments/s0_equivalence.py); other sizes must follow the pre-registered scaling rules, keep
the information rules of the beliefs, and the size-free networks must read any grid.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from algos.mappo import Config, Trainer
from algos.scalable import SizeFreeActor, SizeFreeCritic
from baselines.scripted import Sweep
from belief.particles import ParticleBelief
from belief.render import (ACTOR_CHANNELS, POOLED_CRITIC_CHANNELS, actor_obs, critic_obs_pooled,
                           grids)
from eval import compare, rl_eval, scripted_eval
from eval.splits import split_ids
from sim import constants as C
from sim import team
from sim.arena import arena, check_size
from sim.env_core import VecSearch
from sim.radio import radio_trace
from sim.scenario import make_scenario

IDS = split_ids("validation")[:6]
SF = {"reward.expected_detection": True, "reward.time_aligned": True, "actor.no_drone_id": True,
      "critic.pooled": True, "net.size_free": True}
RUNGS = ((3, 42), (4, 48), (5, 54), (6, 60))


# ---- arena rules --------------------------------------------------------------------------
def test_original_map_equals_the_module_constants():
    a = arena(42)
    assert (a.grid, a.cells, a.horizon) == (C.GRID, C.GRID ** 2, C.HORIZON)
    assert np.array_equal(a.centers, C.CENTERS)
    assert np.array_equal(a.report_low, C.REPORT_LOW) and np.array_equal(a.report_high, C.REPORT_HIGH)
    assert (a.loss_slots(), a.loss_slots(5), a.loss_slots(25)) == (25, 25, 25)
    assert a.particles(2048) == 2048
    xy = np.random.default_rng(0).uniform(-2, 44, (50, 2))
    assert np.array_equal(a.cell_index(xy), C.cell_index(xy))


def test_scaling_rules_are_the_preregistered_table():
    """docs/SCALABLE_TEAMS_PLAN.md, Gate S2 table."""
    table = {48: (16, 114, 28, 30, 25, 2675), 54: (18, 129, 32, 30, 25, 3385),
             60: (20, 143, 36, 35, 25, 4180)}
    for size, row in table.items():
        a = arena(size)
        assert (a.grid, a.horizon, a.loss_slots(), a.loss_slots(5), a.loss_slots(25),
                a.particles(2048)) == row
        assert np.allclose(a.report_low, C.REPORT_LOW * size / 42)
        assert np.allclose(a.report_high, C.REPORT_HIGH * size / 42)
        assert a.centers.shape == (a.cells, 2) and a.centers.max() == size - 1.5


@pytest.mark.parametrize("bad", [29, 31, 44, 75, 42.5, "x"])
def test_size_refusals(bad):
    with pytest.raises((ValueError, TypeError)):
        check_size(bad)


@pytest.mark.parametrize("n,size", RUNGS + ((2, 60), (8, 60), (1, 48)))
def test_starts_follow_the_map(n, size):
    s = team.starts(n, size)
    assert s.shape == (n, 3) and np.all(s[:, 1] == 8.0) and np.all(s[:, 2] == C.ALTITUDE)
    assert np.all(s[:, 0] >= 3.0) and np.all(s[:, 0] <= size - 3.0)
    assert np.isclose(s[:, 0].mean(), size / 2)
    if n > 1:
        assert np.allclose(np.diff(s[:, 0]), min(9.0, (size - 6) / (n - 1)))
    assert np.array_equal(team.starts(3, 42), C.STARTS)


# ---- missions, radio, environment -----------------------------------------------------------
def test_scenario_at_60_m_scales_the_report_box_and_keeps_the_draws():
    base, big = make_scenario(IDS), make_scenario(IDS, size=60, drones=6)
    a = arena(60)
    assert np.all((big.report >= a.report_low) & (big.report <= a.report_high))
    # the same uniforms, mapped into the scaled box
    u = (base.report - C.REPORT_LOW) / (C.REPORT_HIGH - C.REPORT_LOW)
    assert np.allclose(big.report, a.report_low + u * (a.report_high - a.report_low))
    assert np.allclose(big.drift, base.drift) and np.allclose(big.estimated_drift,
                                                              base.estimated_drift)
    assert big.detectors.shape == (143, len(IDS), 6)
    assert np.all((big.target0 >= 2) & (big.target0 <= 58))
    assert np.all(big.target(10_000) <= 59) and np.all(big.target(10_000) >= 1)


@pytest.mark.parametrize("kind,blocked", [("scattered", 36), ("burst5", 35), ("burst25", 25),
                                          ("reliable", 0), ("off", 143)])
def test_radio_loss_slots_at_60_m(kind, blocked):
    trace = radio_trace(int(IDS[0]), kind, drones=6, size=60)
    assert trace.shape == (143, 30)
    assert np.all(trace.sum(0) == blocked)


def test_environment_at_60_m_geofence_horizon_and_capped_time():
    env = VecSearch(IDS[:3], ["reliable"] * 3, drones=6, size=60)
    assert env.own.shape == (3, 6, 400) and env.remote.shape == (3, 6, 400)
    east, west, north = 0, 4, 2                       # never scan: no detection
    while env.active.any() and env.flight.pos[..., 1].min() < 46:
        env.step(np.full((3, 6), north))
    # past the 42 m edge with no crash: the crash and geofence bounds follow the 60 m map
    assert env.active.all() and env.flight.pos[..., 1].min() >= 46 and not env.crashed.any()
    while env.active.any():                           # oscillate inside the map until the limit
        env.step(np.full((3, 6), east if env.t % 2 else west))
    assert env.t == 143 and np.all(env.time == 143) and not env.found.any()
    assert not env.crashed.any()


def test_bullet_physics_and_cem_policies_refuse_other_maps():
    with pytest.raises(ValueError):
        VecSearch(IDS[:1], ["reliable"], physics="bullet", size=48)
    with pytest.raises(SystemExit):
        scripted_eval.evaluate_policy("b3_transit", "validation", "unused", 1, 1, size=48)


# ---- beliefs at 60 m with 6 drones ------------------------------------------------------------
def test_particles_stay_inside_the_map():
    env = VecSearch(IDS, ["reliable"] * len(IDS), drones=6, size=60)
    b = ParticleBelief.from_env(env, n=256)
    assert b.size == 60 and b.horizon == 143 and b.viewers == 7
    assert float(b.x0.min()) >= 2 and float(b.x0.max()) <= 58
    pos = b.positions(143)
    assert float(pos.min()) >= 1 and float(pos.max()) <= 59
    g = grids(b, 0)
    assert g.shape == (len(IDS), 7, 20, 20) and torch.allclose(g.sum((-2, -1)), torch.ones(1))


def test_radio_off_local_belief_uses_only_own_scans_at_60_m():
    ids = IDS[:3]
    outs = []
    for other in (0, 4):
        env = VecSearch(ids, ["off"] * 3, terminate_on_detection=False, drones=6, size=60)
        belief = ParticleBelief.from_env(env, n=256, resample=False)
        own = ParticleBelief.from_env(env, n=256, resample=False)
        rng = np.random.default_rng(1)
        while env.t < 60:
            act = np.full((3, 6), other)
            act[:, 4] = rng.choice([0, 2, 8], 3)
            _, _, _, info = env.step(act)
            belief.update(info, env.t)
            m = np.nonzero(info["scans"][:, 4])[0]
            own.apply_misses(m, np.full(len(m), 5), info["positions"][m, 4, :2],
                             np.full(len(m), env.t))
        assert torch.allclose(belief.weights()[:, 5], own.weights()[:, 5], atol=1e-6)
        outs.append(belief.weights()[:, 5])
    assert torch.allclose(outs[0], outs[1], atol=1e-6)


@pytest.mark.parametrize("radio", ["scattered", "burst25"])
def test_lossy_radio_beliefs_equal_own_scans_plus_delivered_records_at_60_m(radio):
    """Oracle at the cell centres of the 60 m grid (catches a 42 m centre table)."""
    ids, n = IDS[:3], 6
    centers = arena(60).centers
    env = VecSearch(ids, [radio] * 3, drones=n, size=60)
    belief = ParticleBelief.from_env(env, n=256, resample=False)
    oracle = ParticleBelief.from_env(env, n=256, resample=False)
    seen, total = set(), 0
    rng = np.random.default_rng(2)
    while env.active.any() and env.t < 60:
        _, _, _, info = env.step(rng.choice([0, 2, 4, 6, 8], (3, n)))
        belief.update(info, env.t)
        rows, drones = np.nonzero(info["scans"])
        oracle.apply_misses(rows, 1 + drones, info["positions"][rows, drones, :2],
                            np.full(len(rows), env.t))
        d = info["delivered"]
        total += len(d.stamp)
        keep = [k for k in range(len(d.stamp))
                if (key := (int(d.mission[k]), int(d.dst[k]), int(d.src[k]), int(d.stamp[k])))
                not in seen and not seen.add(key)]
        keep = np.array(keep, int)
        if len(keep):
            oracle.apply_misses(d.mission[keep], 1 + d.dst[keep], centers[d.cell[keep]],
                                d.stamp[keep])
    assert total > 0 and max(k[3] for k in seen) <= 143
    assert torch.allclose(belief.weights()[:, 1:], oracle.weights()[:, 1:], atol=1e-6)


def test_other_maps_are_standard_task_only():
    with pytest.raises(ValueError, match="standard"):
        Config(size=48, difficulty="private", flags=SF)


# ---- observations and size-free networks ------------------------------------------------------
def test_observations_at_60_m():
    env = VecSearch(IDS[:2], ["reliable"] * 2, drones=6, size=60)
    b = ParticleBelief.from_env(env, n=128)
    env.step(np.full((2, 6), 2))
    obs = actor_obs(env.observe(), b)
    assert obs.shape == (2, 6, ACTOR_CHANNELS, 20, 20)
    assert torch.allclose(obs[:, :, 1].sum((-2, -1)), torch.ones(1))           # own position
    assert torch.allclose(obs[:, :, 3], torch.full_like(obs[:, :, 3], 1 / 143))
    st = critic_obs_pooled(env.flight.pos, env.t, b)
    assert st.shape == (2, POOLED_CRITIC_CHANNELS, 20, 20)
    assert torch.allclose(st[:, 3].sum((-2, -1)), torch.full((2,), 6.0))         # drone count


@pytest.mark.parametrize("grid", [14, 16, 20])
def test_size_free_actor_is_per_drone_and_equivariant_at_any_grid(grid):
    torch.manual_seed(0)
    actor = SizeFreeActor()
    obs = torch.rand(2, 5, ACTOR_CHANNELS, grid, grid)
    obs[:, :, 1] = 0
    obs[:, :, 1, 3, 4] = 1
    out = actor(obs)
    assert out.shape == (2, 5, 9)
    perm = torch.tensor([4, 2, 0, 1, 3])
    assert torch.allclose(actor(obs[:, perm]), out[:, perm], atol=1e-6)
    changed = obs.clone()
    changed[:, 2] = torch.rand_like(changed[:, 2])
    out2 = actor(changed)
    keep = [0, 1, 3, 4]
    assert torch.allclose(out2[:, keep], out[:, keep], atol=1e-6)
    moved = obs.clone()                      # the own-cell features use the position channel
    moved[:, 0, 1] = 0
    moved[:, 0, 1, grid - 2, 1] = 1
    assert not torch.allclose(actor(moved)[:, 0], out[:, 0])


@pytest.mark.parametrize("grid", [14, 20])
def test_size_free_critic_reads_any_grid(grid):
    v = SizeFreeCritic()(torch.rand(3, POOLED_CRITIC_CHANNELS, grid, grid))
    assert v.shape == (3,) and torch.isfinite(v).all()


def test_config_rules_for_map_size():
    with pytest.raises(ValueError, match="net.size_free"):
        Config(size=48, flags={k: v for k, v in SF.items() if k != "net.size_free"})
    with pytest.raises(ValueError, match="built on"):
        Config(flags={"reward.expected_detection": True, "net.size_free": True})
    with pytest.raises(ValueError):
        Config(init_from="x.pt", flags=SF)
    with pytest.raises(ValueError):
        Config(actor_freeze_updates=3, flags=SF)
    t = Trainer(Config(device="cpu", missions=2, particles=64, flags=SF, gamma=1.0))
    assert type(t.actor) is SizeFreeActor and type(t.critic) is SizeFreeCritic
    assert Trainer(Config(device="cpu", missions=2, particles=64, flags=SF, gamma=1.0,
                          size=60, drones=6)).particles == 131


def test_size_free_training_runs_at_every_rung():
    for n, size in RUNGS[1:]:
        cfg = Config(device="cpu", missions=2, particles=64, budget=300, minibatches=1, epochs=1,
                     chunk=256, gamma=1.0, drones=n, size=size, flags=SF)
        rows = Trainer(cfg).train()
        assert rows and all(np.isfinite(r["kl"]) and np.isfinite(r["v_loss"]) for r in rows)


# ---- fine-tuning ------------------------------------------------------------------------------
def _source(tmp_path):
    from algos.train import main
    out = tmp_path / "src"
    main(["--config", "configs/g1t_sf.yaml", "--seed", "0", "--out", str(out), "--device", "cpu",
          "--missions", "2", "--budget", "150"])
    return out / "final.pt"


def test_fine_tune_loads_the_source_and_freezes_the_actor_for_the_warm_up(tmp_path):
    from eval.provenance import file_sha256
    src = _source(tmp_path)
    s = torch.load(src, weights_only=False)
    kw = dict(device="cpu", missions=2, particles=64, minibatches=1, epochs=1, chunk=256,
              gamma=1.0, drones=5, size=54, flags=SF, init_from=str(src),
              init_sha256=file_sha256(src))
    t = Trainer(Config(budget=10_000, actor_freeze_updates=2, **kw))
    for k, v in s["actor"].items():
        assert torch.equal(t.actor.state_dict()[k], v)
    for k, v in s["critic"].items():
        assert torch.equal(t.critic.state_dict()[k], v)
    actor0 = {k: v.clone() for k, v in t.actor.state_dict().items()}
    critic0 = {k: v.clone() for k, v in t.critic.state_dict().items()}
    for update in range(3):
        r = t.collect()
        t.targets(r)
        stats = t.update(r)
        same_actor = all(torch.equal(actor0[k], v) for k, v in t.actor.state_dict().items())
        assert same_actor == (update < 2)
        assert (stats["grad_actor"] == 0) == (update < 2)      # logged after the freeze
    assert not all(torch.equal(critic0[k], v) for k, v in t.critic.state_dict().items())


def test_fine_tune_refuses_another_file_or_other_networks(tmp_path):
    from eval.provenance import file_sha256
    src = _source(tmp_path)
    with pytest.raises(ValueError, match="sha256"):
        Trainer(Config(device="cpu", missions=2, particles=64, flags=SF, gamma=1.0,
                       init_from=str(src), init_sha256="0" * 64))
    other = {k: v for k, v in SF.items() if k != "net.size_free"}
    with pytest.raises(ValueError, match="network flags"):
        Trainer(Config(device="cpu", missions=2, particles=64, flags=other, gamma=1.0,
                       init_from=str(src), init_sha256=file_sha256(src)))


def test_train_cli_records_the_fine_tune_source(tmp_path):
    from algos.train import main
    from eval.provenance import file_sha256
    src = _source(tmp_path)
    out = tmp_path / "ft"
    main(["--config", "configs/g1t_sf_ft.yaml", "--seed", "0", "--out", str(out), "--device",
          "cpu", "--missions", "2", "--budget", "150", "--drones", "4", "--size", "48",
          "--init-from", str(src)])
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["init_sha256"] == file_sha256(src) and cfg["size"] == 48 and cfg["drones"] == 4
    assert cfg["actor_freeze_updates"] == 5 and (out / "done.json").exists()


# ---- evaluation and records -------------------------------------------------------------------
def test_rl_eval_at_another_map_size_records_it_and_refuses_fixed_grid_actors(tmp_path,
                                                                           monkeypatch):
    src = _source(tmp_path)
    monkeypatch.setenv("DRONE_EVAL_LEDGER", str(tmp_path / "ledger.jsonl"))
    rl_eval.main([str(src.parent), "--split", "validation", "--actions", "sampled", "--device",
                  "cpu", "--limit", "2", "--batch", "2", "--drones", "6", "--size", "60"])
    h = json.loads((src.parent / "eval_validation_sampled.json").read_text(encoding="utf-8"))
    assert h["header"]["size"] == 60 and h["header"]["train_size"] == 42
    assert h["header"]["drones"] == 6
    row = json.loads((tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["size"] == 60
    from algos.scalable import IdFreeActor
    ckpt = tmp_path / "noid.pt"
    torch.save({"actor": IdFreeActor().state_dict(),
                "cfg": {"flags": {"actor.no_drone_id": True}}}, ckpt)
    with pytest.raises(SystemExit, match="42 m grid"):
        rl_eval.load_actor(ckpt, "cpu", 4, 48)


def test_scripted_references_at_other_map_sizes(tmp_path, monkeypatch):
    monkeypatch.setenv("DRONE_EVAL_LEDGER", str(tmp_path / "ledger.jsonl"))
    for p in ("b1_sweep", "b2_greedy", "b2_radio_greedy"):
        doc = scripted_eval.evaluate_policy(p, "validation", tmp_path, 3, 3, drones=6, size=60)
        assert doc["header"]["size"] == 60
    route = Sweep.make_route(6, 60)
    assert route[:, :, 1].min() == 8 and route[:, :, 1].max() == 53
    assert np.array_equal(Sweep.make_route(3, 42), Sweep.make_route(3))
    assert route[:, :, 0].max() < 60 and route[:, :, 0].min() > 0


def test_compare_refuses_mixing_map_sizes_and_names_the_size():
    a = {"ids": np.arange(3), "radios": np.array(C.RADIOS)}
    old = ("old", {"split": "validation"}, a)
    same = ("same", {"split": "validation", "size": 42}, a)
    big = ("big", {"split": "validation", "size": 48}, a)
    compare.check_same([old, same], compare.MATCH)
    with pytest.raises(compare.CompareError, match="size"):
        compare.check_same([old, big], compare.MATCH)
    assert compare.HEADER_DEFAULTS["size"] == 42
    for label in ("g1t_sf", "g1t_sf_ft", "g1t_sf_scratch", "g1t_sf_x"):
        assert sorted(compare.LABEL_FLAGS[label]) == sorted(k for k, v in SF.items() if v)
    assert compare.LABEL_SETTINGS["g1t_sf_ft"]["budget"] == 300_000
    assert "61791fc867073f5e526095a7c2f81a69cb1eff49" in compare.GOLDEN_PARENTS


def test_g1t_noid_reproduces_its_fingerprint_from_61791fc():
    """Gate S2/S parent: the default map with net.size_free off is unchanged since the EXP-011
    run commit. Machine-specific like the other goldens (D-025): recorded on the implementer's
    laptop."""
    from tests._g1_golden import fingerprint
    golden = json.loads(open("tests/data/g1t_noid_cpu_fingerprint_61791fc.json",
                             encoding="utf-8").read())
    flags = {k: v for k, v in SF.items() if k in ("reward.expected_detection",
                                                  "reward.time_aligned", "actor.no_drone_id")}
    assert fingerprint(flags, gamma=1.0, time_cost=0.01) == golden


def test_modal_rung_runs_check_the_source_and_evaluate_at_the_rung():
    """cloud/modal_runs.py (read as text; modal is not imported in tests): fine-tunes start only
    from a finished source run, evaluations copy done.json and pass the map size."""
    text = open("cloud/modal_runs.py", encoding="utf-8").read()
    rung = text[text.index("def run_rung"):text.index("@app.function(volumes")]
    assert '"--init-from"' in rung and 'done.json").exists()' in rung
    assert '"--size", str(size)' in rung and '"--drones", str(drones)' in rung
    transfer = text[text.index("def eval_transfer"):text.index("def rung_dir")]
    assert '"done.json"' in transfer and '"--size", str(size)' in transfer
    assert 'return f"n{drones}" if size == 42 else f"n{drones}_s{size}"' in text


# ---- Gate S2 QA attempt 1, blocker 1: mechanisms the first tests missed ----------------------
def test_size_free_actor_head_uses_the_features_at_the_own_cell():
    """M03: the head input is [features at the one-hot cell of channel 1, mean, max]."""
    torch.manual_seed(1)
    actor = SizeFreeActor()
    obs = torch.rand(1, 2, ACTOR_CHANNELS, 16, 16)
    obs[:, :, 1] = 0
    obs[0, 0, 1, 5, 9] = 1
    obs[0, 1, 1, 12, 2] = 1
    f = actor.trunk(obs.flatten(0, 1))
    own = torch.stack([f[0, :, 5, 9], f[1, :, 12, 2]])
    z = torch.cat([own, f.mean((-2, -1)), f.amax((-2, -1))], -1)
    expected = actor.head(actor.mlp(z)).view(1, 2, 9)
    assert torch.allclose(actor(obs), expected, atol=1e-6)


def _spy_sizes(monkeypatch, module):
    seen = []
    real = module.VecSearch

    class Spy(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            seen.append((self.drones, self.size))
    monkeypatch.setattr(module, "VecSearch", Spy)
    return seen


def test_evaluations_simulate_the_map_their_header_names(tmp_path, monkeypatch):
    """M10/M23: rl_eval and scripted_eval run the 60 m map (spy on VecSearch), a miss scores
    the 60 m limit (143 steps, 71.5 s), and the actor's beliefs use the scaled particle count."""
    import eval.run_matrix as rm
    seen = _spy_sizes(monkeypatch, rm)
    monkeypatch.setenv("DRONE_EVAL_LEDGER", str(tmp_path / "ledger.jsonl"))
    doc = scripted_eval.evaluate_policy("b1_sweep", "validation", tmp_path, 2, 2, drones=6,
                                        size=60)
    assert set(seen) == {(6, 60)} and doc["header"]["size"] == 60
    src = _source(tmp_path)
    used = []
    real = rl_eval.ActorPolicy

    def policy(actor, n, particles=2048, **kw):
        used.append(particles)
        return real(actor, n, particles=particles, **kw)
    monkeypatch.setattr(rl_eval, "ActorPolicy", policy)
    seen.clear()
    rl_eval.main([str(src.parent), "--split", "validation", "--actions", "mode", "--device",
                  "cpu", "--limit", "2", "--batch", "2", "--drones", "6", "--size", "60"])
    assert set(seen) == {(6, 60)} and set(used) == {arena(60).particles(2048)}
    h = json.loads((src.parent / "eval_validation_mode.json").read_text(encoding="utf-8"))
    assert h["header"]["particles_used"] == 4180
    _, arrays = rl_eval.read_results(src.parent / "eval_validation_mode.npz")
    capped = np.asarray(arrays["capped_s"], float)
    assert capped.max() <= 71.5
    found = np.asarray(arrays["found"], bool)
    assert np.all(capped[~found] == 71.5)


def test_training_rollouts_use_the_map_and_the_scaled_particle_count(monkeypatch):
    """M11/M12: Trainer.collect simulates its map and gives every belief round(2048 s^2)."""
    import algos.mappo as mp
    seen = _spy_sizes(monkeypatch, mp)
    counts = []
    real = mp.ParticleBelief.from_env

    def from_env(env, *a, **kw):
        counts.append(kw.get("n"))
        return real(env, *a, **kw)
    monkeypatch.setattr(mp.ParticleBelief, "from_env", staticmethod(from_env))
    t = Trainer(Config(device="cpu", missions=2, particles=2048, flags=SF, gamma=1.0, drones=5,
                       size=54))
    t.collect()
    assert seen == [(5, 54)] and counts == [3385]


def test_particle_prior_reaches_beyond_the_42_m_clip_at_60_m():
    """M18: x0 is clipped at size - 2 = 58, not at 40."""
    env = VecSearch(IDS, ["reliable"] * len(IDS), drones=6, size=60)
    b = ParticleBelief.from_env(env, n=2048)
    assert float(b.x0.max()) > 41 and float(b.x0.max()) <= 58
    b.logw[:] = torch.log(torch.full_like(b.logw, 1e-12))
    b.logw[..., 0] = 0.0                                 # force resampling of every viewer
    b.resample_if_needed(1)
    assert float(b.x0.max()) <= 58 and float(b.x0.min()) >= 2


def test_public_forecast_is_clipped_at_the_map_edge():
    """M16: the forecast (Greedy's prior centre) is clipped to [0, size], not [0, 42]."""
    env = VecSearch(IDS, ["reliable"] * len(IDS), drones=6, size=60)
    f = env.scenario.forecast(400)
    assert float(f.max()) > 42 and float(f.max()) <= 60 and float(f.min()) >= 0
    env.t = 400
    assert np.array_equal(env.forecast(), f)


def test_fine_tune_loads_the_value_normaliser(tmp_path):
    """M08: the value normaliser of the source is loaded, not a fresh one."""
    from eval.provenance import file_sha256
    src = _source(tmp_path)
    s = torch.load(src, weights_only=False)
    t = Trainer(Config(device="cpu", missions=2, particles=64, gamma=1.0, drones=4, size=48,
                       flags=SF, init_from=str(src), init_sha256=file_sha256(src)))
    fresh = Trainer(Config(device="cpu", missions=2, particles=64, gamma=1.0, flags=SF))
    assert json.dumps(t.norm.state(), default=str) == json.dumps(s["norm"], default=str)
    assert json.dumps(t.norm.state(), default=str) != json.dumps(fresh.norm.state(), default=str)


def test_environment_refuses_other_tasks_at_other_map_sizes():
    with pytest.raises(ValueError, match="standard"):
        VecSearch(IDS[:1], ["reliable"], difficulty="private", size=48)


# ---- Gate S2 QA attempt 1, blocker 2: compare checks the EXP-012 run labels -------------------
def test_compare_checks_the_exp012_run_labels():
    ok_src = {"drones": 3, "size": 42}
    ok_ft = {"drones": 4, "size": 48, "init_from": "x/final.pt", "init_sha256": "ab"}
    rung = {"drones": 4, "size": 48}
    compare.check_exp012_run("g1t_sf", ok_src, rung, "z")            # zero-shot copy at a rung
    compare.check_exp012_run("g1t_sf_ft", ok_ft, rung, "f")
    compare.check_exp012_run("g1t_sf_scratch", {"drones": 4, "size": 48}, rung, "c")
    bad = [("g1t_sf", {"drones": 4, "size": 48}, rung),                    # source not at 3/42
           ("g1t_sf_ft", {"drones": 4, "size": 48}, rung),                 # fine-tune without source
           ("g1t_sf_scratch", ok_ft, rung),                                # scratch with a source
           ("g1t_sf_x", {"drones": 6, "size": 60, "init_sha256": "ab"}, {"drones": 6, "size": 60}),
           ("g1t_sf_ft", ok_ft, {"drones": 6, "size": 60}),                # evaluated elsewhere
           ("g1t_sf_scratch", {"drones": 6, "size": 60}, rung)]
    for label, cfg, header in bad:
        with pytest.raises(compare.CompareError):
            compare.check_exp012_run(label, cfg, header, "bad")


# ---- EXP-012 analysis script (Gate S2 QA attempt 1, blocker 3) --------------------------------
def _write_eval(path, n, size, capped, seed=None, sha="x", actions="sampled"):
    from eval.rl_eval import write_results
    from eval.run_matrix import Outcome
    m = capped.shape[1]
    z = np.zeros(m, int)
    results = {r: Outcome(np.arange(20_000_000, 20_000_000 + m), [r] * m, capped[k] < 70,
                          z.astype(bool), (capped[k] * 2).astype(int), z, z, z, z, z, z, z)
               for k, r in enumerate(C.RADIOS)}
    header = {"split": "validation", "full_split": True, "drones": n, "size": size,
              "actions": actions, "seed": seed, "checkpoint_sha256": sha}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_results(path.parent, path.stem, results, header)


def _rung(root, n, size, z, f, refs):
    base = root / f"n{n}_s{size}"
    for arm, label, vals in (("Z", "g1t_sf", z), ("F", "g1t_sf_ft", f)):
        for s in range(4):
            d = base / label / f"seed{s}"
            _write_eval(d / "eval_validation_sampled.npz", n, size, vals[s], seed=s, sha=f"{label}{s}")
            (d / "done.json").write_text(json.dumps({"final_sha256": f"{label}{s}"}))
            if label == "g1t_sf_ft":                    # fine-tune seed s starts from source seed s
                (d / "config.json").write_text(json.dumps({
                    "init_sha256": f"g1t_sf{s}", "budget": 300_000, "actor_freeze_updates": 5,
                    "drones": n, "size": size, "flags": dict(SF)}))
            if label == "g1t_sf":                       # the source run the zero-shot copy came from
                src = root / "g1t_sf" / f"seed{s}"
                src.mkdir(parents=True, exist_ok=True)
                (src / "done.json").write_text(json.dumps({"final_sha256": f"g1t_sf{s}"}))
    for p, v in refs.items():
        _write_eval(base / "scripted" / f"eval_validation_{p}.npz", n, size, v)


def test_exp012_transfer_rule_per_rung_and_arm(tmp_path):
    from experiments import exp012_transfer as et
    rng = np.random.default_rng(0)
    base = rng.uniform(15, 40, (5, 300))
    refs = {"b1_sweep": base + 4, "b2_greedy": base, "b2_radio_greedy": base + 1}
    noise = rng.normal(0, 15, (5, 300))
    noise -= noise.mean()
    # 4@48: Z clearly better, F crosses 0 (tiny noisy gain); 6@60: Z has one worse seed, F better
    _rung(tmp_path, 4, 48, np.stack([base - 3] * 4), np.stack([base - 0.1 + noise] * 4), refs)
    _rung(tmp_path, 6, 60, np.stack([base - 4] * 3 + [base + 1]), np.stack([base - 5] * 4), refs)
    s = et.summarise(tmp_path, [(4, 48), (6, 60)], [0, 1, 2, 3], "sampled", resamples=500)
    assert s["4@48"]["best_reference"] == "b2_greedy"
    assert s["4@48"]["arms"]["Z"]["transfers"] and not s["4@48"]["arms"]["F"]["transfers"]
    f48 = s["4@48"]["arms"]["F"]
    assert f48["low"] < 0 < f48["high"]
    z60 = s["6@60"]["arms"]["Z"]
    assert z60["high"] < 0 and z60["seeds_better"] == 3 and not z60["transfers"]
    assert s["6@60"]["arms"]["F"]["transfers"]
    assert "| 4@48 m |" in et.table(s, "sampled", [0, 1, 2, 3])


def test_exp012_transfer_refuses_wrong_map_and_unchecked_checkpoints(tmp_path):
    from experiments import exp012_transfer as et
    base = np.full((5, 20), 20.0)
    refs = {p: base + 1 for p in et.REFERENCES}
    _rung(tmp_path, 4, 48, np.stack([base] * 4), np.stack([base] * 4), refs)
    _write_eval(tmp_path / "n4_s48" / "scripted" / "eval_validation_b2_greedy.npz", 4, 42,
                base)                                         # reference simulated at 42 m
    with pytest.raises(SystemExit, match="42 m"):
        et.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], "sampled", resamples=50)
    _rung(tmp_path, 4, 48, np.stack([base] * 4), np.stack([base] * 4), refs)
    (tmp_path / "n4_s48" / "g1t_sf_ft" / "seed2" / "done.json").write_text(
        json.dumps({"final_sha256": "other"}))
    with pytest.raises(SystemExit, match="done.json"):
        et.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], "sampled", resamples=50)
    with pytest.raises(SystemExit, match="pre-registers"):
        et.main(["--root", str(tmp_path), "--rungs", "4@48", "--seeds", "0", "1"])



# ---- Gate S2 QA attempt 2: fine-tune source and compare.load end to end -----------------------
def test_exp012_transfer_refuses_a_fine_tune_from_another_source_seed(tmp_path):
    from experiments import exp012_transfer as et
    base = np.full((5, 20), 20.0)
    _rung(tmp_path, 4, 48, np.stack([base] * 4), np.stack([base - 1] * 4),
          {p: base + 1 for p in et.REFERENCES})
    et.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], "sampled", resamples=50)
    cfg = tmp_path / "n4_s48" / "g1t_sf_ft" / "seed0" / "config.json"
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "init_sha256": "g1t_sf3"}))
    with pytest.raises(SystemExit, match="init_sha256"):
        et.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], "sampled", resamples=50)


COMMIT = "c" * 40
HEADER = {"split": "validation", "split_range": "20000000-20000019", "id_first": 20000000,
          "id_last": 20000019, "missions": 20, "full_split": True, "physics": "fast",
          "difficulty": "standard", "batch": 100, "device": "cuda", "kind": "rl",
          "method": "mappo", "provenance": {"git_commit": COMMIT}}


def _compare_run(d, label, seed, train, evaluated, init=""):
    """A fake but complete run directory for eval.compare (config, log, manifest, evaluation)."""
    from eval.rl_eval import write_results
    from eval.run_matrix import Outcome
    d.mkdir(parents=True, exist_ok=True)
    settings = compare.LABEL_SETTINGS[label]
    cfg = {"method": "mappo", "seed": seed, "flags": dict(SF), "drones": train[0], "size": train[1],
           "init_from": "src/final.pt" if init else "", "init_sha256": init, **settings}
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "manifest_train.json").write_text(json.dumps({"git_commit": COMMIT}))
    (d / "log.jsonl").write_text("".join(json.dumps(
        {"update": u, "kl": 0.01, "clipfrac": 0.1, "explained_variance": 0.9, "entropy": 1.0,
         "steps": 1000 * u}) + "\n" for u in range(1, 4)))
    sha = f"{label}-{seed}"
    (d / "done.json").write_text(json.dumps({"final_sha256": sha}))
    m, z = 20, np.zeros(20, int)
    res = {r: Outcome(np.arange(20_000_000, 20_000_000 + m), [r] * m, np.ones(m, bool),
                      z.astype(bool), np.full(m, 30 + seed), z, z, z, z, z, z, z) for r in C.RADIOS}
    write_results(d, "eval_validation_sampled", res, {
        **HEADER, "seed": seed, "actions": "sampled", "checkpoint_sha256": sha,
        "drones": evaluated[0], "size": evaluated[1]})


def _compare_rung(root, ft_train=(4, 48), ft_init=None):
    rung = root / "n4_s48"
    for s in range(4):
        _compare_run(rung / "g1t_sf" / f"seed{s}", "g1t_sf", s, (3, 42), (4, 48))
        init = (ft_init or (lambda k: f"g1t_sf-{k}"))(s)
        _compare_run(rung / "g1t_sf_ft" / f"seed{s}", "g1t_sf_ft", s, ft_train, (4, 48), init)
    from eval.rl_eval import write_results
    from eval.run_matrix import Outcome
    z = np.zeros(20, int)
    for p in ("b1_sweep", "b2_greedy", "b2_radio_greedy"):
        res = {r: Outcome(np.arange(20_000_000, 20_000_020), [r] * 20, np.ones(20, bool),
                          z.astype(bool), np.full(20, 60), z, z, z, z, z, z, z) for r in C.RADIOS}
        write_results(rung / "scripted", f"eval_validation_{p}", res, {
            **HEADER, "kind": "scripted", "method": p, "policy": p, "drones": 4, "size": 48})
    return rung


def _load(rung):
    import argparse
    args = argparse.Namespace(root=str(rung), methods=["g1t_sf", "g1t_sf_ft"], seeds=[0, 1, 2, 3],
                              split="validation", actions="sampled", scripted=str(rung / "scripted"),
                              policies=["b1_sweep", "b2_greedy", "b2_radio_greedy"],
                              baseline="g1t_sf", parent_commit=None)
    return compare.load(args)


def test_compare_load_accepts_the_h4_layout_and_refuses_mislabelled_runs(tmp_path):
    """N03 / blocker 3: check_exp012_run runs inside compare.load; blocker 1: fine-tune seed k
    must start from source seed k."""
    _load(_compare_rung(tmp_path / "ok"))
    with pytest.raises(compare.CompareError, match="trained at"):
        _load(_compare_rung(tmp_path / "rung", ft_train=(5, 54)))     # trained 5/54, evaluated 4/48
    with pytest.raises(compare.CompareError, match="init_sha256"):
        _load(_compare_rung(tmp_path / "seed", ft_init=lambda k: f"g1t_sf-{(k + 1) % 4}"))
    with pytest.raises(compare.CompareError, match="init_from"):
        _load(_compare_rung(tmp_path / "none", ft_init=lambda k: ""))


def test_run_field_exemption_is_only_for_exp012_labels():
    """M27: two non-EXP-012 runs trained on different maps or teams are still refused."""
    base = {"method": "mappo", "seed": 0, "flags": {}, "gamma": 1.0, "time_cost": 0.01}
    with pytest.raises(compare.CompareError):
        compare.check_configs({"g1t/seed0": {**base, "size": 42},
                               "g1t_noid/seed0": {**base, "size": 48}})
    with pytest.raises(compare.CompareError):
        compare.check_configs({"g1t/seed0": {**base, "drones": 3},
                               "g1t_noid/seed0": {**base, "drones": 5}})



def test_exp012_transfer_uses_the_seed_mean_and_checks_z_and_f_provenance(tmp_path):
    """Gate S2 QA attempt 3: N12 (seed-mean, not one seed), note 2 (Z copy = source final.pt),
    note 3 (fine-tune config as pre-registered)."""
    from experiments import exp012_transfer as et
    base = np.full((5, 30), 30.0) + np.arange(30)
    refs = {p: base for p in et.REFERENCES}
    seeds = np.stack([base - 8, base - 1, base - 1, base - 2])   # mean -3, seed 0 alone -8
    _rung(tmp_path, 4, 48, seeds, seeds, refs)
    s = et.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], "sampled", resamples=200)
    assert abs(s["4@48"]["arms"]["Z"]["diff"] - (-3.0)) < 1e-9
    (tmp_path / "g1t_sf" / "seed1" / "done.json").write_text(json.dumps({"final_sha256": "other"}))
    with pytest.raises(SystemExit, match="source run"):
        et.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], "sampled", resamples=50)
    _rung(tmp_path, 4, 48, seeds, seeds, refs)
    cfg = tmp_path / "n4_s48" / "g1t_sf_ft" / "seed2" / "config.json"
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "budget": 400_000}))
    with pytest.raises(SystemExit, match="pre-registration"):
        et.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], "sampled", resamples=50)
