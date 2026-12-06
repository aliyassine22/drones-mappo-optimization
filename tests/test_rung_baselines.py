"""EXP-014 baselines at the EXP-012 rungs (Gate B, D-030): B3 Lookahead extended to n drones and
larger maps and re-tuned by CEM per rung; vanilla MAPPO (B4) on the size-free networks; the
analysis script. The original 3-drone, 42 m CEM policies must be unchanged (also checked by the
same-machine equivalence, experiments/s0_equivalence.py)."""
import json

import numpy as np
import pytest

from baselines import cem_policies as cem
from eval import compare, scripted_eval
from eval.splits import SPLITS, split_ids
from sim import constants as C
from sim.arena import arena
from sim.env_core import VecSearch

IDS = split_ids("validation")[:4]
W42 = np.load(cem.WEIGHTS / "lookahead-search.npy")


# ---- extended Lookahead ------------------------------------------------------------------------
@pytest.mark.parametrize("drones,size", [(4, 42), (3, 48), (6, 60)])
def test_original_lookahead_still_refuses_other_teams_and_maps(drones, size):
    with pytest.raises(ValueError):
        cem.lookahead(len(IDS))(VecSearch(IDS, ["reliable"] * 4, drones=drones, size=size))


def test_general_sectors_reduce_to_left_middle_right_for_three_drones():
    """The n-drone band rule with n = 3 equals the original left/middle/right rule."""
    env = VecSearch(IDS, ["reliable"] * 4)
    p = cem.PathSearch(len(IDS), W42)
    p._setup(env)
    width = p.weights[4]
    original = p.sectors(env, width)
    x = p.centers[:, 0]
    bounds = cem.band_bounds(env.report_view()[:, :, 0], width[:, :, 0], 3, 42)
    general = (x[None, None, :, None] > bounds[:, :, None, :]).sum(-1) == np.arange(3)[None, :, None]
    assert np.array_equal(general, original)      # no cell centre lies exactly on a boundary


def test_six_drone_sectors_partition_the_map_left_to_right():
    env = VecSearch(IDS, ["reliable"] * 4, drones=6, size=60)
    p = cem.RetunedLookahead(len(IDS), W42)
    p(env)
    inner = p.policy
    valid = inner.sectors(env, inner.weights[4])
    assert valid.shape == (4, 6, arena(60).cells)
    assert np.all(valid.sum(1) == 1)                     # every cell belongs to exactly one drone
    x = inner.centers[:, 0]
    mean_x = [(x * valid[0, i]).sum() / max(1, valid[0, i].sum()) for i in range(6)]
    nonempty = [m for i, m in enumerate(mean_x) if valid[0, i].any()]
    assert nonempty == sorted(nonempty)                 # drone i's band lies left of drone i+1's


def test_retuned_lookahead_runs_on_the_60_m_map_and_refuses_missing_weights(monkeypatch, tmp_path):
    env = VecSearch(IDS, ["scattered"] * 4, drones=6, size=60)
    pol = cem.RetunedLookahead(len(IDS), W42)
    while env.active.any():
        a = pol(env)
        assert a.shape == (4, 6) and a.min() >= 0 and a.max() <= 8
        env.step(a)
    assert pol.policy.grid == 20 and pol.policy.centers.shape == (400, 2)
    assert env.found.mean() > 0
    monkeypatch.setattr(cem, "WEIGHTS", tmp_path)
    with pytest.raises(ValueError, match="re-tuned"):
        cem.RetunedLookahead(1)(VecSearch(IDS[:1], ["reliable"], drones=4, size=48))


def test_retuned_lookahead_refuses_other_tasks_at_other_sizes():
    with pytest.raises(ValueError):
        VecSearch(IDS[:1], ["reliable"], difficulty="hard", size=48)


# ---- CEM tuner ---------------------------------------------------------------------------------
def test_cem_tuner_uses_training_missions_only_and_picks_the_best_finalist(monkeypatch):
    from experiments import cem_tune as ct
    seen = []
    real = ct.score

    def spy(weights, ids, radios, drones, size):
        seen.extend(int(i) for i in ids)
        return real(weights, ids, radios, drones, size)
    monkeypatch.setattr(ct, "score", spy)
    log = ct.tune(4, 48, generations=2, population=4, missions=8, elite=2, selection=16)
    low, high = SPLITS["train"]
    assert seen and all(low <= i < high for i in seen)
    assert log["chosen"] == int(np.argmin(log["finalist_capped_s"]))
    assert log["weights"] == log["finalists"][log["chosen"]]
    assert len(log["finalists"]) == 3 and log["finalists"][0] == W42.tolist()
    for g in log["generations"]:
        c = np.array(g["cohort"])
        assert np.all(c >= ct.LOW - 1e-12) and np.all(c <= ct.HIGH + 1e-12)
    again = ct.tune(4, 48, generations=2, population=4, missions=8, elite=2, selection=16)
    assert again["weights"] == log["weights"]                          # reproducible


def test_cem_score_is_mean_capped_time():
    from experiments import cem_tune as ct
    from eval.run_matrix import run
    ids, radios = list(SPLITS["train"][0] + np.arange(3)), ["reliable"] * 3
    s = ct.score(np.stack([W42, W42]), ids, radios, 4, 48)
    out = run(ids, radios, lambda n: ct._Fixed(n, W42), drones=4, size=48)
    assert np.allclose(s, (out.time * 0.5).mean())


def test_cem_tuner_cli_saves_weights_and_refuses_the_original_rung(tmp_path, monkeypatch):
    from experiments import cem_tune as ct
    monkeypatch.setattr(ct, "GENERATIONS", 1)
    monkeypatch.setattr(ct, "POPULATION", 3)
    monkeypatch.setattr(ct, "MISSIONS", 4)
    monkeypatch.setattr(ct, "ELITE", 2)
    monkeypatch.setattr(ct, "SELECTION", 4)
    monkeypatch.setattr(ct, "tune", lambda d, s, **kw: {"weights": W42.tolist(), "drones": d})
    ct.main(["--drones", "5", "--size", "54", "--out", str(tmp_path)])
    assert np.allclose(np.load(tmp_path / "lookahead-n5-s54.npy"), W42)
    assert "provenance" in json.loads((tmp_path / "lookahead-n5-s54.json").read_text())
    with pytest.raises(SystemExit):
        ct.main(["--drones", "3", "--size", "42", "--out", str(tmp_path)])


def test_scripted_eval_keys_the_retuned_policy_by_its_rung_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(cem, "WEIGHTS", tmp_path)
    monkeypatch.setattr(scripted_eval, "BASELINES", tmp_path.parent)
    with pytest.raises(SystemExit, match="cem_tune"):
        scripted_eval.policy_key("b3_lookahead_rt", 6, 60)
    assert "b3_lookahead_rt" not in scripted_eval.DEFAULT + scripted_eval.TEAM_DEFAULT


def test_scripted_eval_runs_the_retuned_policy_with_rung_weights(tmp_path, monkeypatch):
    wdir = tmp_path / "baselines" / "weights"
    wdir.mkdir(parents=True)
    np.save(wdir / "lookahead-n4-s48.npy", W42)
    (tmp_path / "baselines" / "cem_policies.py").write_text("x")
    monkeypatch.setattr(cem, "WEIGHTS", wdir)
    monkeypatch.setattr(scripted_eval, "BASELINES", tmp_path / "baselines")
    monkeypatch.setenv("DRONE_EVAL_LEDGER", str(tmp_path / "ledger.jsonl"))
    doc = scripted_eval.evaluate_policy("b3_lookahead_rt", "validation", tmp_path / "out", 2, 2,
                                        drones=4, size=48)
    assert "weights/lookahead-n4-s48.npy" in doc["header"]["policy_files"]
    assert doc["header"]["size"] == 48 and doc["header"]["drones"] == 4


# ---- vanilla MAPPO (B4) on the size-free networks ---------------------------------------------
def test_b4_size_free_config_and_training_at_a_rung():
    from algos.mappo import Trainer
    from algos.scalable import SizeFreeActor, SizeFreeCritic
    from algos.train import load_config
    cfg = load_config("configs/b4_sf.yaml", device="cpu", missions=2, particles=64, budget=200,
                      drones=5, size=54)
    assert cfg.gamma == 0.995 and not cfg.flags["reward.expected_detection"]
    assert sorted(k for k, v in cfg.flags.items() if v) == sorted(compare.LABEL_FLAGS["b4_sf"])
    t = Trainer(cfg)
    assert type(t.actor) is SizeFreeActor and type(t.critic) is SizeFreeCritic and not t.g1
    rows = t.train()
    assert rows and all(np.isfinite(r["kl"]) for r in rows)


def test_compare_checks_b4_runs_at_a_rung():
    compare.check_exp012_run("b4_sf", {"drones": 6, "size": 60}, {"drones": 6, "size": 60}, "ok")
    with pytest.raises(compare.CompareError):
        compare.check_exp012_run("b4_sf", {"drones": 6, "size": 60}, {"drones": 4, "size": 48}, "x")
    with pytest.raises(compare.CompareError):
        compare.check_exp012_run("b4_sf", {"drones": 6, "size": 60, "init_sha256": "a"},
                                 {"drones": 6, "size": 60}, "x")
    assert compare.LABEL_SETTINGS["b4_sf"]["budget"] == 2_000_000


# ---- EXP-014 analysis ---------------------------------------------------------------------------
def _eval(path, n, size, capped, seed=None, sha="x", extra=None):
    from eval.rl_eval import write_results
    from eval.run_matrix import Outcome
    m = capped.shape[1]
    z = np.zeros(m, int)
    res = {r: Outcome(np.arange(20_000_000, 20_000_000 + m), [r] * m, capped[k] < 70,
                      z.astype(bool), (capped[k] * 2).astype(int), z, z, z, z, z, z, z)
           for k, r in enumerate(C.RADIOS)}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_results(path.parent, path.stem, res, {"split": "validation", "full_split": True,
                                                "drones": n, "size": size, "actions": "sampled",
                                                "seed": seed, "checkpoint_sha256": sha,
                                                **(extra or {})})


SF = ["actor.no_drone_id", "critic.pooled", "net.size_free"]
G1T = ["reward.expected_detection", "reward.time_aligned"]


def _layout(root, n, size, f, b4, cemv, refs, b4_cfg=None, cem_files=None):
    base = root / f"n{n}_s{size}"
    for s in range(4):
        src = root / "g1t_sf" / f"seed{s}"
        src.mkdir(parents=True, exist_ok=True)
        (src / "done.json").write_text(json.dumps({"final_sha256": f"z{s}"}))
        z = base / "g1t_sf" / f"seed{s}"
        _eval(z / "eval_validation_sampled.npz", n, size, f[s] + 1, seed=s, sha=f"z{s}")
        (z / "done.json").write_text(json.dumps({"final_sha256": f"z{s}"}))
        d = base / "g1t_sf_ft" / f"seed{s}"
        _eval(d / "eval_validation_sampled.npz", n, size, f[s], seed=s, sha=f"f{s}")
        (d / "done.json").write_text(json.dumps({"final_sha256": f"f{s}"}))
        (d / "config.json").write_text(json.dumps({
            "init_sha256": f"z{s}", "budget": 300_000, "actor_freeze_updates": 5, "drones": n,
            "size": size, "flags": {k: True for k in SF + G1T}}))
    for s, v in enumerate(b4):
        d = base / "b4_sf" / f"seed{s}"
        _eval(d / "eval_validation_sampled.npz", n, size, v, seed=s, sha=f"b{s}")
        (d / "done.json").write_text(json.dumps({"final_sha256": f"b{s}"}))
        from experiments.exp014_baselines import b4_expected_config
        cfg = {**b4_expected_config(n, size), "seed": s, "device": "cuda"}
        (d / "config.json").write_text(json.dumps({**cfg, **(b4_cfg or {})}))
    for p, v in refs.items():
        _eval(base / "scripted" / f"eval_validation_{p}.npz", n, size, v)
    files = cem_files or {f"weights/lookahead-n{n}-s{size}.npy": "h"}
    _eval(base / "scripted" / "eval_validation_b3_lookahead_rt.npz", n, size, cemv,
          extra={"policy_files": files})


def test_exp014_rules(tmp_path):
    from experiments import exp014_baselines as eb
    rng = np.random.default_rng(0)
    base = rng.uniform(15, 40, (5, 300))
    refs = {p: base + 9 for p in ("b1_sweep", "b2_greedy", "b2_radio_greedy")}
    f = np.stack([base - 0.4, base - 0.6, base - 0.5, base - 0.5])
    _layout(tmp_path, 4, 48, f, np.stack([base + 2] * 4), base + 3, refs)          # F wins both
    noise = rng.normal(0, 12, (5, 300))
    noise -= noise.mean()
    _layout(tmp_path, 6, 60, f, np.stack([base - 0.4 + noise] * 2), base - 2, refs)  # mixed
    s48 = eb.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], [0, 1, 2, 3], "sampled", resamples=300)
    r = s48["4@48"]
    assert r["F_vs_B4"]["F_better"] and not r["F_vs_B4"]["B4_better"]
    assert r["F_vs_CEM"]["F_better"] and not r["F_vs_CEM"]["CEM_better"]
    s60 = eb.summarise(tmp_path, [(6, 60)], [0, 1, 2, 3], [0, 1], "sampled", resamples=300)
    r = s60["6@60"]
    assert not r["F_vs_B4"]["F_better"] and r["F_vs_B4"]["low"] < 0 < r["F_vs_B4"]["high"]
    assert r["F_vs_CEM"]["CEM_better"] and not r["F_vs_CEM"]["F_better"]
    assert "| 6@60 m |" in eb.table(s60, "sampled", [0, 1, 2, 3], [0, 1])


def test_exp014_refuses_wrong_b4_runs_and_cem_weights(tmp_path):
    from experiments import exp014_baselines as eb
    base = np.full((5, 20), 20.0)
    refs = {p: base + 9 for p in ("b1_sweep", "b2_greedy", "b2_radio_greedy")}
    f = np.stack([base] * 4)
    _layout(tmp_path, 4, 48, f, np.stack([base] * 4), base, refs, b4_cfg={"budget": 1_000_000})
    with pytest.raises(SystemExit, match="B4"):
        eb.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], [0, 1, 2, 3], "sampled", resamples=50)
    _layout(tmp_path, 4, 48, f, np.stack([base] * 4), base, refs,
            cem_files={"weights/lookahead-search.npy": "h"})
    with pytest.raises(SystemExit, match="weights tuned"):
        eb.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], [0, 1, 2, 3], "sampled", resamples=50)
    _layout(tmp_path, 4, 48, f, np.stack([base] * 4), base, refs, b4_cfg={"init_sha256": "z0"})
    with pytest.raises(SystemExit, match="B4"):
        eb.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], [0, 1, 2, 3], "sampled", resamples=50)



# ---- Gate B QA attempt 1: empty sectors and the mechanisms the first tests missed ------------
def test_band_bounds_hand_checked_cases():
    """M01/M02: the boundary formula and the shift into the map."""
    b = cem.band_bounds(np.array([[24.0]]), np.array([[4.0]]), 4, 48)
    assert np.allclose(b, [[[16.0, 24.0, 32.0]]])                   # report_x + 8 (k - 1)
    b = cem.band_bounds(np.array([[10.0]]), np.array([[4.0]]), 4, 48)
    assert np.allclose(b, [[[3.0, 11.0, 19.0]]])                    # shifted right into [3, 45]
    b = cem.band_bounds(np.array([[44.0]]), np.array([[4.0]]), 4, 48)
    assert np.allclose(b, [[[29.0, 37.0, 45.0]]])                   # shifted left
    b = cem.band_bounds(np.array([[30.0]]), np.array([[8.0]]), 6, 60)  # span 64 > 54: even
    assert np.allclose(b, [[[10.0, 20.0, 30.0, 40.0, 50.0]]])
    b3 = cem.band_bounds(np.array([[21.0]]), np.array([[4.0]]), 3, 42)
    assert np.allclose(b3, [[[17.0, 25.0]]])                        # report_x -/+ w


@pytest.mark.parametrize("n,size", [(4, 48), (5, 54), (6, 60)])
@pytest.mark.parametrize("width", [2.5, 8.0])
def test_no_sector_is_ever_empty(n, size, width):
    """Blocker 1: widths at both CEM bounds, reports at the corners of the report box."""
    ar = arena(size)
    corners = np.array([ar.report_low[0], ar.report_high[0], size / 2])
    x = ar.centers[:, 0]
    b = cem.band_bounds(np.repeat(corners[:, None], n, 1), np.full((3, 1), width), n, size)
    band = (x[None, None, :, None] > b[:, :, None, :]).sum(-1)
    for i in range(n):
        assert ((band == i).any(-1)).all()
    env = VecSearch(split_ids("validation")[:20], ["reliable"] * 20, drones=n, size=size)
    w = W42.copy()
    w[4] = width
    pol = cem.RetunedLookahead(20, w)
    pol(env)
    valid = pol.policy.sectors(env, pol.policy.weights[4])
    assert valid.any(-1).all()


def test_extended_lookahead_uses_the_map_cell_index_and_refuses_other_tasks():
    """M26, M27."""
    env = VecSearch(IDS, ["reliable"] * 4, drones=6, size=60)
    pol = cem.RetunedLookahead(4, W42)
    pol(env)
    assert pol.policy.index(np.array([[59.0, 59.0]]))[0] == 399
    with pytest.raises(ValueError, match="standard"):
        cem.RetunedLookahead(1, W42)(VecSearch(IDS[:1], ["reliable"], drones=4,
                                               difficulty="hard"))


def test_cem_update_keeps_the_best_candidates_the_mean_and_the_spread_floor(monkeypatch):
    """M06 (elite = lowest capped time), M08 (spread floor), M10 (candidate 0 = mean)."""
    from experiments import cem_tune as ct
    target = (ct.LOW + ct.HIGH) / 2

    def fake(weights, ids, radios, drones, size):         # lower is better: distance to target
        return np.abs((np.asarray(weights) - target) / (ct.HIGH - ct.LOW)).sum(-1)
    monkeypatch.setattr(ct, "score", fake)
    log = ct.tune(4, 48, generations=3, population=12, missions=4, elite=3, selection=4)
    prev_mean, prev_spread = np.array(log["start"]), ct.SPREAD
    for g in log["generations"]:
        c, s = np.array(g["cohort"]), np.array(g["capped_s"])
        assert np.allclose(c[0], prev_mean)                                      # M10
        assert np.allclose(g["mean"], c[np.argsort(s)[:3]].mean(0))             # M06
        assert np.all(np.array(g["spread"]) >= 0.55 * prev_spread - 1e-12)      # M08
        prev_mean, prev_spread = np.array(g["mean"]), np.array(g["spread"])
    start = fake(np.array([log["start"]]), 0, 0, 0, 0)[0]
    assert fake(np.array([log["weights"]]), 0, 0, 0, 0)[0] < start


def test_exp014_b4_better_cem_better_and_seed_mean(tmp_path):
    """M15-M18 (both 'baseline better' rules), M23 (seed mean, not one seed)."""
    from experiments import exp014_baselines as eb
    rng = np.random.default_rng(1)
    base = rng.uniform(15, 40, (5, 300))
    refs = {p: base + 9 for p in ("b1_sweep", "b2_greedy", "b2_radio_greedy")}
    f = np.stack([base + 2.2, base + 1.8, base + 2.0, base + 2.0])
    _layout(tmp_path, 4, 48, f, np.stack([base] * 4), base - 1, refs)     # both baselines better
    r = eb.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], [0, 1, 2, 3], "sampled",
                     resamples=300)["4@48"]
    assert r["F_vs_B4"]["B4_better"] and not r["F_vs_B4"]["F_better"]
    assert r["F_vs_CEM"]["CEM_better"] and not r["F_vs_CEM"]["F_better"]
    f2 = np.stack([base - 8, base + 1, base + 1, base + 1])               # mean -1.25, seed 0 -8
    _layout(tmp_path, 5, 54, f2, np.stack([base] * 2), base, refs)
    r = eb.summarise(tmp_path, [(5, 54)], [0, 1, 2, 3], [0, 1], "sampled", resamples=300)["5@54"]
    assert abs(r["F_vs_CEM"]["diff"] - (-1.25)) < 1e-9 and abs(r["F_vs_B4"]["diff"] + 1.25) < 1e-9
    assert not r["F_vs_CEM"]["F_better"] and not r["F_vs_CEM"]["CEM_better"]   # seeds disagree
    assert not r["F_vs_B4"]["B4_better"]


@pytest.mark.parametrize("breakage", ["no_done", "hash", "rung", "actions", "gamma", "freeze",
                                      "init", "seed", "cem_rung", "cem_missions", "flags",
                                      "trained_rung", "method"])
def test_exp014_input_checks(tmp_path, breakage):
    """M11, M19-M22 and the full-config B4 check (gamma, init_from, actor_freeze_updates)."""
    from experiments import exp014_baselines as eb
    base = np.full((5, 20), 20.0)
    refs = {p: base + 9 for p in ("b1_sweep", "b2_greedy", "b2_radio_greedy")}
    f = np.stack([base] * 4)
    b4_cfg = {"gamma": {"gamma": 1.0}, "freeze": {"actor_freeze_updates": 5},
              "init": {"init_from": "x.pt"}, "seed": {"seed": 3},
              "flags": {"flags": {**{k: True for k in SF}, "reward.expected_detection": True}},
              "trained_rung": {"drones": 5, "size": 54},
              "method": {"method": "ippo"}}.get(breakage)
    _layout(tmp_path, 4, 48, f, np.stack([base] * 4), base, refs, b4_cfg=b4_cfg)
    b4 = tmp_path / "n4_s48" / "b4_sf" / "seed1"
    if breakage == "no_done":
        (b4 / "done.json").unlink()
    elif breakage == "hash":
        (b4 / "done.json").write_text(json.dumps({"final_sha256": "other"}))
    elif breakage == "rung":
        _eval(b4 / "eval_validation_sampled.npz", 5, 54, base, seed=1, sha="b1")
    elif breakage == "actions":
        _eval(b4 / "eval_validation_sampled.npz", 4, 48, base, seed=1, sha="b1",
              extra={"actions": "mode"})
    elif breakage == "cem_rung":
        _eval(tmp_path / "n4_s48" / "scripted" / "eval_validation_b3_lookahead_rt.npz", 4, 42,
              base, extra={"policy_files": {"weights/lookahead-n4-s48.npy": "h"}})
    elif breakage == "cem_missions":
        _eval(tmp_path / "n4_s48" / "scripted" / "eval_validation_b3_lookahead_rt.npz", 4, 48,
              np.full((5, 19), 20.0), extra={"policy_files": {"weights/lookahead-n4-s48.npy": "h"}})
    with pytest.raises(SystemExit):
        eb.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], [0, 1, 2, 3], "sampled", resamples=50)


def test_compare_label_settings_refuse_a_b4_run_with_another_gamma():
    """M30."""
    cfg = {"gamma": 0.995, "budget": 2_000_000, "actor_freeze_updates": 0}
    compare.check_label_settings("b4_sf", cfg, "ok")
    with pytest.raises(compare.CompareError, match="gamma"):
        compare.check_label_settings("b4_sf", {**cfg, "gamma": 1.0}, "x")


def test_a_drone_with_an_empty_sector_may_choose_any_cell(monkeypatch):
    """Defensive fallback (unreachable with band_bounds' shift): forced empty sectors."""
    env = VecSearch(IDS, ["reliable"] * 4, drones=4, size=48)
    pol = cem.RetunedLookahead(4, W42)
    pol(env)
    monkeypatch.setattr(cem, "band_bounds", lambda rx, w, d, size: np.full(rx.shape + (d - 1,), 1e3))
    valid = pol.policy.sectors(env, pol.policy.weights[4])
    assert valid[:, 0].all() and valid[:, 1:].all()      # drone 0 owns all; others fall back



# ---- Gate B QA attempt 2, notes 1-2 ------------------------------------------------------------
def test_exp014_baseline_better_rules_are_exact(tmp_path):
    """M16b/c/d (B4 better needs the interval above 0 AND >= 80% of B4 seeds) and M18 (CEM
    better needs every F seed above CEM's mean)."""
    from experiments import exp014_baselines as eb
    rng = np.random.default_rng(3)
    base = rng.uniform(15, 40, (5, 300))
    refs = {p: base + 9 for p in ("b1_sweep", "b2_greedy", "b2_radio_greedy")}
    f = np.stack([base + 2.0] * 4)
    # B4: interval above 0 (B4 faster on average), but only 3 of 4 B4 seeds below F's mean
    b4 = np.stack([base, base, base, base + 2.05])
    _layout(tmp_path, 4, 48, f, b4, base + 9, refs)
    r = eb.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], [0, 1, 2, 3], "sampled",
                     resamples=2000)["4@48"]
    assert r["F_vs_B4"]["low"] > 0 and r["F_vs_B4"]["B4_seeds_better"] == 3
    assert not r["F_vs_B4"]["B4_better"]                           # 3 of 4 < 80%
    # CEM: faster than F's seed mean (interval above 0), but one F seed is below CEM's mean
    f2 = np.stack([base + 2.5, base + 2.5, base + 2.5, base - 1.5])
    _layout(tmp_path, 5, 54, f2, np.stack([base] * 4), base + 1.0, refs)
    r = eb.summarise(tmp_path, [(5, 54)], [0, 1, 2, 3], [0, 1, 2, 3], "sampled",
                     resamples=300)["5@54"]
    assert r["F_vs_CEM"]["low"] > 0 and r["F_vs_CEM"]["F_seeds_better"] == 1
    assert not r["F_vs_CEM"]["CEM_better"]                         # not every F seed above
    # the same with all B4 seeds faster: B4 better; interval above 0 needed, not just high > 0
    _layout(tmp_path, 4, 48, f, np.stack([base] * 4), base + 1.0, refs)
    r = eb.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], [0, 1, 2, 3], "sampled",
                     resamples=300)["4@48"]
    assert r["F_vs_B4"]["B4_better"] and r["F_vs_CEM"]["CEM_better"]
    noise = rng.normal(0, 12, (5, 300))
    noise -= noise.mean()
    _layout(tmp_path, 4, 48, np.stack([base + 0.3 + noise] * 4), np.stack([base] * 4),
            base + 1.0, refs)                                      # interval crosses 0
    r = eb.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], [0, 1, 2, 3], "sampled",
                     resamples=300)["4@48"]
    assert r["F_vs_B4"]["low"] < 0 < r["F_vs_B4"]["high"] and not r["F_vs_B4"]["B4_better"]


def test_exp014_table_reports_the_best_untuned_heuristic(tmp_path):
    from experiments import exp014_baselines as eb
    base = np.full((5, 20), 20.0)
    refs = {"b1_sweep": base + 9, "b2_greedy": base + 3, "b2_radio_greedy": base + 4}
    _layout(tmp_path, 4, 48, np.stack([base] * 4), np.stack([base] * 4), base, refs)
    s = eb.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], [0, 1, 2, 3], "sampled", resamples=50)
    assert s["4@48"]["best_heuristic"] == {"policy": "b2_greedy", "capped_s": 23.0}
    assert "23.00 (b2_greedy)" in eb.table(s, "sampled", [0, 1, 2, 3], [0, 1, 2, 3])


def test_compare_load_refuses_a_b4_run_with_another_gamma(tmp_path):
    """M30b: check_label_settings runs inside compare.load."""
    import argparse
    from tests.test_map_size import _compare_run
    root = tmp_path / "n4_s48"
    for s in range(2):
        _compare_run(root / "b4_sf" / f"seed{s}", "b4_sf", s, (4, 48), (4, 48))
        _compare_run(root / "g1t_sf_ft" / f"seed{s}", "g1t_sf_ft", s, (4, 48), (4, 48), "x")
    for s in range(2):
        cfg = root / "b4_sf" / f"seed{s}" / "config.json"
        c = json.loads(cfg.read_text())
        c["flags"] = {k: True for k in SF}                         # B4: no G1/G1-T flags
        c["gamma"] = 1.0 if s == 1 else 0.995                      # seed 1 has the wrong gamma
        cfg.write_text(json.dumps(c))
    args = argparse.Namespace(root=str(root), methods=["b4_sf", "g1t_sf_ft"], seeds=[0, 1],
                              split="validation", actions="sampled", scripted=str(root),
                              policies=[], baseline="b4_sf", parent_commit=None)
    with pytest.raises(compare.CompareError, match="gamma"):
        compare.load(args)
