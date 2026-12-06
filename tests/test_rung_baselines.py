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
    k = np.arange(2)
    bounds = env.report_view()[:, :, 0, None, None] + 2 * width[..., None] * (k - 0.5)
    general = (x[None, None, :, None] > bounds).sum(-1) == np.arange(3)[None, :, None]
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
        cfg = {"method": "mappo", "budget": 2_000_000, "drones": n, "size": size,
               "flags": {k: True for k in SF}, "init_sha256": ""}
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
