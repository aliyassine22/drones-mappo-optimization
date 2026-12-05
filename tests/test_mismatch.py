"""Model-mismatch variants (EXP-006): the true world changes, every model keeps assuming `standard`."""
import numpy as np
import pytest

from sim.constants import DETECTION_PROBABILITY, DIFFICULTIES, DRONES, MISMATCH, RADIOS, SCAN
from sim.env_core import VecSearch
from sim.scenario import make_scenario


def test_mismatch_variants_assume_the_standard_model_and_others_assume_themselves():
    assert set(MISMATCH) == {"mm_pd60", "mm_r30", "mm_sigma9", "mm_drift2"}
    for k in MISMATCH:
        assert DIFFICULTIES[k].belief == "standard"
    for k in ("standard", "hard"):
        d = DIFFICULTIES[k]
        assert d.belief == k and d.detection_probability == DETECTION_PROBABILITY
        assert d.drift_scale == 1.0


def test_drift_scale_changes_only_the_drift_and_the_rng_order():
    ids = np.arange(5000, 5100)
    a, b = make_scenario(ids), make_scenario(ids, drift_scale=2.0)
    assert np.allclose(a.report, b.report) and np.allclose(a.target0, b.target0)
    assert np.allclose(a.detectors, b.detectors)
    assert np.allclose(b.drift, 2.0 * a.drift)                  # uniform(-2x, 2x) from the same draw


def test_true_detection_probability_is_used_by_the_environment():
    """Same detector uniforms: a scan inside the footprint hits iff u < P_d(true)."""
    ids = np.arange(9000, 9200)
    radios = [RADIOS[0]] * len(ids)
    hits = {}
    for k in ("standard", "mm_pd60"):
        env = VecSearch(ids, radios, difficulty=k, terminate_on_detection=False)
        n = 0
        for _ in range(60):
            _, _, _, info = env.step(np.full((len(ids), DRONES), SCAN))
            n += int(info["detected"].sum())
        hits[k] = n
    assert hits["mm_pd60"] < hits["standard"]


def test_actor_policy_belief_uses_the_assumed_model():
    from algos.critics import Actor
    from algos.mappo import ActorPolicy
    ids = np.arange(9300, 9304)
    env = VecSearch(ids, ["reliable"] * 4, difficulty="mm_r30")
    pol = ActorPolicy(Actor(), 4, particles=128, device="cpu")
    pol(env)
    assert pol.belief.radius == DIFFICULTIES["standard"].radius != env.difficulty.radius


def test_rl_eval_refuses_a_variant_whose_model_differs_from_training(tmp_path):
    import json
    from eval import rl_eval
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"difficulty": "hard", "particles": 128,
                                                 "method": "mappo", "seed": 0}))
    import torch
    from algos.critics import Actor
    torch.save({"actor": Actor().state_dict()}, run / "final.pt")
    with pytest.raises(SystemExit, match="assumes the 'standard' model"):
        rl_eval.main([str(run), "--split", "validation", "--actions", "sampled", "--device", "cpu",
                      "--limit", "2", "--env-variant", "mm_pd60"])


# ---- QA EXP-006 attempt 1, blocking issue 1: the true-world side --------------------------------
def test_each_variant_changes_the_true_world_only_where_it_should():
    ids = np.arange(9400, 9600)
    radios = ["reliable"] * len(ids)
    std = VecSearch(ids, radios)
    for k in MISMATCH:
        env = VecSearch(ids, radios, difficulty=k)
        s, v = std.scenario, env.scenario
        assert np.allclose(s.report, v.report) and np.allclose(s.detectors, v.detectors)
        # report noise: target0 = clip(report + sigma * z); unclipped targets scale by sigma ratio
        dz_s, dz_v = s.target0 - s.report, v.target0 - v.report
        inner = (np.abs(s.target0 - 21) < 15).all(1) & (np.abs(v.target0 - 21) < 15).all(1)
        ratio = env.difficulty.report_sigma / std.difficulty.report_sigma
        assert np.allclose(dz_v[inner], ratio * dz_s[inner])
        assert np.allclose(v.drift, env.difficulty.drift_scale * s.drift)
        assert env.difficulty.radius == (3.0 if k == "mm_r30" else std.difficulty.radius)
        assert env.difficulty.detection_probability == (0.60 if k == "mm_pd60" else 0.75)
    assert VecSearch(ids, radios, difficulty="mm_sigma9").difficulty.report_sigma == 9.0
    assert VecSearch(ids, radios, difficulty="mm_drift2").difficulty.drift_scale == 2.0


def _scan_at_offset(difficulty, offset):
    """Drones hover at `offset` metres from the target and scan; count detections."""
    ids = np.arange(9600, 9800)
    env = VecSearch(ids, ["reliable"] * len(ids), difficulty=difficulty, terminate_on_detection=False)
    hits = 0
    for _ in range(8):
        tgt = env.target()
        env.flight.pos[..., 0] = tgt[:, None, 0] + offset
        env.flight.pos[..., 1] = tgt[:, None, 1]
        env.flight.vel[:] = 0
        _, _, _, info = env.step(np.full((len(ids), DRONES), SCAN))
        hits += int(info["detected"].sum())
    return hits


def test_environment_uses_the_true_scan_radius():
    # 3.2 m is inside the assumed 3.4 m footprint but outside the true 3.0 m one.
    assert _scan_at_offset("standard", 3.2) > 0
    assert _scan_at_offset("mm_r30", 3.2) == 0


def test_cem_actions_do_not_depend_on_the_true_radius():
    """Same missions, worlds differing only in the true radius: the CEM policies read the ASSUMED
    radius, so their actions are identical step by step (no termination on detection)."""
    from eval.scripted_eval import POLICIES
    ids = np.arange(9800, 9840)
    for name in ("b3_transit", "b3_lookahead", "b3_miss_likelihood"):
        acts = []
        for k in ("standard", "mm_r30"):
            env = VecSearch(ids, ["reliable"] * len(ids), difficulty=k, terminate_on_detection=False)
            pol = POLICIES[name][0](len(ids))
            seq = []
            for _ in range(25):
                a = pol(env)
                seq.append(np.asarray(a).copy())
                _, _, _, info = env.step(a)
                if hasattr(pol, "update"):
                    pol.update(env, info)
            acts.append(np.stack(seq))
        assert np.array_equal(acts[0], acts[1]), name


def test_rl_eval_evaluates_the_requested_variant(tmp_path, monkeypatch):
    import json
    import torch
    from algos.critics import Actor
    from eval import rl_eval
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"difficulty": "standard", "particles": 64,
                                                 "method": "mappo", "seed": 0}))
    torch.save({"actor": Actor().state_dict()}, run / "final.pt")
    seen = {}
    real = rl_eval.run_crossed

    def spy(ids, make_policy, physics="fast", batch=100, difficulty="standard", **kw):
        seen["difficulty"] = difficulty      # **kw: later arguments (drones, scalable teams)
        return real(ids, make_policy, physics=physics, batch=batch, difficulty=difficulty, **kw)
    monkeypatch.setattr(rl_eval, "run_crossed", spy)
    monkeypatch.setenv("DRONE_EVAL_LEDGER", str(tmp_path / "ledger.jsonl"))
    rl_eval.main([str(run), "--split", "validation", "--actions", "sampled", "--device", "cpu",
                  "--limit", "2", "--env-variant", "mm_r30"])
    assert seen["difficulty"] == "mm_r30"
    header = json.loads((run / "eval_validation_sampled.json").read_text())
    assert (header.get("header", header)).get("difficulty") == "mm_r30" or "mm_r30" in json.dumps(header)
