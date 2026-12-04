"""EXP-009 (G1-T on the hard task) and EXP-010 (G1-T ablation: gamma = 1 vs time cost).

Both experiments are configuration-only: no new code path. These tests pin the configs, the
comparison labels, the hard-task golden parent and the objective each ablation arm optimises.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from algos.gae import gae
from algos.rewards import expected_detection_terms
from algos.train import load_config
from eval import compare as cmp
from experiments.run_queue import CONFIGS
from sim.constants import COST

ROOT = Path(__file__).resolve().parents[1]
ED, TA = "reward.expected_detection", "reward.time_aligned"


def flags_on(cfg):
    return sorted(k for k, v in cfg.flags.items() if v)


def raw(path):
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


# ---- configs differ from their parent only in the intended keys ----------------------------
@pytest.mark.parametrize("label, parent, changed", [
    ("g1t_hard", "g1t", {"difficulty"}),           # EXP-009: G1-T, hard task
    ("g1t_hard", "g1_hard", {"gamma", "flags"}),     # EXP-009: same task as its comparison parent
    ("g1_gamma1", "g1", {"gamma"}),                  # EXP-010 arm A
    ("g1t_gamma0995", "g1t", {"gamma"}),             # EXP-010 arm B
    ("g1t_gamma0995", "g1", {"flags"}),              # arm B = G1 + time-cost reward
    ("g1_gamma1", "g1t", {"flags"}),                 # arm A = G1-T without the time-cost reward
])
def test_config_differs_from_parent_only_in_intended_keys(label, parent, changed):
    a = load_config(ROOT / CONFIGS[label]).__dict__
    b = load_config(ROOT / CONFIGS[parent]).__dict__
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert diff == changed, (label, parent, diff)


def test_arm_settings():
    a = load_config(ROOT / CONFIGS["g1_gamma1"])
    assert flags_on(a) == [ED] and a.gamma == 1.0
    b = load_config(ROOT / CONFIGS["g1t_gamma0995"])
    assert flags_on(b) == sorted([ED, TA]) and b.gamma == 0.995 and b.time_cost == 0.01
    h = load_config(ROOT / CONFIGS["g1t_hard"])
    assert flags_on(h) == sorted([ED, TA]) and h.gamma == 1.0 and h.difficulty == "hard"


@pytest.mark.parametrize("label", ["g1t_hard", "g1_gamma1", "g1t_gamma0995"])
def test_comparison_labels_match_their_configs(label):
    cfg = load_config(ROOT / CONFIGS[label])
    assert sorted(cmp.LABEL_FLAGS[label]) == flags_on(cfg)
    for k, v in cmp.LABEL_SETTINGS[label].items():
        assert getattr(cfg, k) == v
    assert cmp.CONFIG_METHOD[label] == cfg.method


# ---- the objective each arm optimises -------------------------------------------------------
def _ret0(terms, q):
    done = torch.zeros_like(q)
    done[-1] = 1.0
    _, ret = gae(terms["reward"], torch.zeros(len(q) + 1, 1, dtype=torch.float64), terms["discount"],
                 done, 1.0)
    return float(ret[0, 0])


Q = torch.tensor([0.0, 0.1, 0.3, 0.0, 0.5, 0.2], dtype=torch.float64)[:, None]
ONE, ZERO = torch.ones_like(Q), torch.zeros_like(Q)


def test_arm_a_gamma1_return_is_detection_probability_minus_cost_times_expected_steps():
    """G1 with gamma = 1: E[return] = sum_t s_t (q_t - c) = P(found) - c E[steps]."""
    t = expected_detection_terms(Q, ZERO, ONE, 1.0, COST)
    s = t["survival"]
    p_found = 1.0 - float(torch.prod(1.0 - Q))
    assert _ret0(t, Q) == pytest.approx(p_found - COST * float(s.sum()), rel=1e-12)
    assert float((s * Q).sum()) == pytest.approx(p_found, rel=1e-12)


def test_arm_b_time_cost_with_discount_is_discounted_expected_steps():
    """G1-T reward with gamma = 0.995: E[return] = -c sum_t gamma^t s_t (not the metric)."""
    g = 0.995
    t = expected_detection_terms(Q, ZERO, ONE, g, COST, True, 0.01)
    gt = g ** torch.arange(len(Q), dtype=torch.float64)[:, None]
    assert _ret0(t, Q) == pytest.approx(-0.01 * float((gt * t["survival"]).sum()), rel=1e-12)
    assert torch.equal(t["reward"], -0.01 * ONE)


def test_only_full_g1t_equals_minus_cost_times_expected_steps():
    """The two arms each break the G1-T identity in one place; G1-T keeps it."""
    full = expected_detection_terms(Q, ZERO, ONE, 1.0, COST, True, 0.01)
    target = -0.01 * float(full["survival"].sum())
    assert _ret0(full, Q) == pytest.approx(target, rel=1e-12)
    arm_b = expected_detection_terms(Q, ZERO, ONE, 0.995, COST, True, 0.01)
    assert _ret0(arm_b, Q) != pytest.approx(target, rel=1e-6)


# ---- hard-task golden parent (EXP-004 runs at 158a0e3) ------------------------------------
def test_hard_task_g1_reproduces_its_golden_fingerprint_from_158a0e3():
    """The current code trains hard-task G1 bit for bit as commit 158a0e3 did (EXP-004), so those
    runs and the hard scripted references are a valid --parent-commit for EXP-009."""
    from tests._g1_golden import fingerprint
    path = ROOT / cmp.GOLDEN_PARENTS["158a0e3152b414a08d4c37067ffd494e3e223548"]
    golden = json.loads(path.read_text(encoding="utf-8"))
    assert fingerprint({ED: True}, difficulty="hard") == golden


def test_hard_golden_differs_from_standard_golden():
    """Guard: the hard fingerprint is not accidentally the standard-task one."""
    hard = json.loads((ROOT / "tests/data/g1_hard_cpu_fingerprint_158a0e3.json").read_text())
    std = json.loads((ROOT / "tests/data/g1_cpu_fingerprint_4c17303.json").read_text())
    assert hard["weights_sha256"] != std["weights_sha256"]
    assert np.isfinite([float(x) for row in hard["rows"] for x in row]).all()
