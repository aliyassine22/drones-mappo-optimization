"""G1-T: time-aligned objective on top of G1 (EXP-008)."""
import numpy as np
import pytest
import torch

from algos.gae import gae
from algos.mappo import Config, Trainer
from algos.rewards import expected_detection_terms
from sim.constants import COST

G1T = {"reward.expected_detection": True, "reward.time_aligned": True}


def test_return_is_minus_cost_times_expected_capped_steps():
    """gamma = 1, lambda = 1, V = 0: the return at t = 0 equals -c * sum_t s_t, i.e. -c times the
    expected number of steps until detection or the horizon."""
    q = torch.tensor([0.0, 0.1, 0.3, 0.0, 0.5, 0.2], dtype=torch.float64)[:, None]
    zero = torch.zeros_like(q)
    t = expected_detection_terms(q, zero, torch.ones_like(q), 1.0, COST, True, 0.01)
    done = zero.clone()
    done[-1] = 1.0                                            # horizon
    _, ret = gae(t["reward"], torch.zeros(len(q) + 1, 1, dtype=torch.float64), t["discount"], done, 1.0)
    assert float(ret[0, 0]) == pytest.approx(-0.01 * float(t["survival"].sum()), rel=1e-12)


def test_return_matches_monte_carlo_capped_steps():
    """Same identity against simulated detections: E[steps until detection, capped] = sum_t s_t."""
    rng = np.random.default_rng(0)
    q = rng.uniform(0, 0.15, 100)
    steps = []
    for _ in range(200_000 // 10):
        u = rng.random((10, 100)) < q
        first = np.where(u.any(1), u.argmax(1) + 1, 100)
        steps.extend(first.tolist())
    s = np.concatenate([[1.0], np.cumprod(1 - q[:-1])])
    assert np.mean(steps) == pytest.approx(s.sum(), rel=0.01)


def test_crash_keeps_its_penalty_and_masked_steps_are_zero():
    q = torch.tensor([[0.2], [0.0]])
    crash = torch.tensor([[0.0], [1.0]])
    t = expected_detection_terms(q, crash, torch.tensor([[1.0], [1.0]]), 1.0, COST, True, 0.01)
    assert torch.allclose(t["reward"][:, 0], torch.tensor([-0.01, -1.01]))
    t = expected_detection_terms(q, crash, torch.zeros(2, 1), 1.0, COST, True, 0.01)
    assert torch.equal(t["reward"], torch.zeros(2, 1))


def test_g1t_requires_g1_and_trains():
    with pytest.raises(ValueError, match="G1"):
        Config(flags={"reward.time_aligned": True})
    cfg = Config(device="cpu", missions=4, particles=128, budget=300, minibatches=2, epochs=1,
                 chunk=256, gamma=1.0, flags=G1T)
    tr = Trainer(cfg)
    rows = tr.train()
    assert rows and np.isfinite(rows[-1]["kl"])
    r = tr.collect()
    tr.targets(r)
    assert float(r.ret.max()) <= 0.0 + 1e-6                    # all returns are time costs


def test_g1t_train_cli(tmp_path):
    import json
    from algos import train
    out = tmp_path / "g1t"
    train.main(["--config", "configs/g1t_time_aligned.yaml", "--seed", "1", "--out", str(out),
                "--missions", "4", "--device", "cpu", "--budget", "300"])
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["gamma"] == 1.0 and cfg["flags"]["reward.time_aligned"] and cfg["time_cost"] == 0.01


def test_g1t_reproduces_its_golden_fingerprint_from_a44b784():
    """G1-T is a parent for later increments (compare.GOLDEN_PARENTS): bit-identical behaviour."""
    import json
    from pathlib import Path
    from tests._g1_golden import fingerprint
    golden = json.loads(Path(__file__).with_name("data").joinpath(
        "g1t_cpu_fingerprint_a44b784.json").read_text(encoding="utf-8"))
    assert fingerprint(G1T, gamma=1.0, time_cost=0.01) == golden
