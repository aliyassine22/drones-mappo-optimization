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
