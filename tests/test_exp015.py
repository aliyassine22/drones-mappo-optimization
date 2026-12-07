"""EXP-015 (test-split confirmation and the radio analysis): ledger keys per deployment, the split
option of the EXP-012/EXP-014 analyses, and the pre-registered radio rules HR1/HR2."""
from __future__ import annotations

import json

import numpy as np
import pytest

from eval import ledger
from eval.splits import SPLITS
from sim import constants as C

SF = ["actor.no_drone_id", "critic.pooled", "net.size_free"]
G1T = ["reward.expected_detection", "reward.time_aligned"]
OFF = C.RADIOS.index("off")


# ---- ledger: one test use per checkpoint and deployment ----------------------------------------
def _h(split="test_fast", actions="sampled", drones=4, size=48, difficulty="standard"):
    return {"split": split, "full_split": True, "limit": None, "actions": actions,
            "difficulty": difficulty, "drones": drones, "size": size}


def test_method_key_separates_deployments_and_refuses_a_repeat(tmp_path):
    path = tmp_path / "ledger.jsonl"
    sha = "ab" * 32
    ledger.begin(_h(), ledger.method_key(sha, _h()), path=path)
    for other in (_h(actions="mode"), _h(drones=5, size=54), _h(difficulty="hard"),
                  _h(split="test_bullet")):
        ledger.begin(other, ledger.method_key(sha, other), path=path)       # other method: allowed
    with pytest.raises(ledger.LedgerRefusal):
        ledger.begin(_h(), ledger.method_key(sha, _h()), path=path)         # the same one again
    with pytest.raises(ledger.LedgerRefusal):
        ledger.begin(_h(actions="mode"), ledger.method_key(sha, _h(actions="mode")), path=path)
    assert ledger.method_key(sha, _h()) != ledger.method_key("cd" * 32, _h())


def test_rl_eval_ledger_key_includes_the_deployment(tmp_path, monkeypatch):
    """rl_eval calls method_key with its header; a sampled then a mode test of one checkpoint are two
    keys, a second sampled one is refused (checked through main with a stub evaluation)."""
    from eval import rl_eval
    path = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(ledger, "LEDGER", path)
    calls = []

    def fake_begin(header, key, reuse_test=False, path=None):
        calls.append(key)
        raise SystemExit("stop")
    monkeypatch.setattr(ledger, "begin", fake_begin)
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.setattr(rl_eval, "resolve_checkpoint", lambda r, c: run / "final.pt")
    (run / "final.pt").write_bytes(b"x")
    monkeypatch.setattr(rl_eval, "run_settings", lambda r, c, d: {
        "difficulty": "standard", "particles": 64, "method": "g1t_sf", "seed": 0,
        "train_drones": 3, "train_size": 42})
    for actions in ("sampled", "mode"):
        with pytest.raises(SystemExit):
            rl_eval.main([str(run), "--split", "test_fast", "--actions", actions, "--drones", "4",
                          "--size", "48", "--device", "cpu"])
    from eval.provenance import file_sha256
    sha = file_sha256(run / "final.pt")
    assert calls == [f"{sha}|sampled|standard|n4|s48", f"{sha}|mode|standard|n4|s48"]


def test_scripted_ledger_key_differs_by_rung(tmp_path, monkeypatch):
    from eval import scripted_eval
    calls = []

    def fake_begin(header, key, reuse_test=False, path=None):
        calls.append((header["size"], key))
        raise SystemExit("stop")
    monkeypatch.setattr(ledger, "begin", fake_begin)
    for n, size in ((4, 48), (6, 60)):
        with pytest.raises(SystemExit):
            scripted_eval.evaluate_policy("b1_sweep", "test_fast", tmp_path, drones=n, size=size)
    (s1, k1), (s2, k2) = calls
    base, _ = scripted_eval.policy_key("b1_sweep", 4, 48)
    assert k1 == f"{base}|deterministic|standard|n4|s48" and k2.endswith("|n6|s60") and k1 != k2


# ---- fixtures on any split ----------------------------------------------------------------------
def _eval(path, n, size, capped, split, seed=None, sha="x", extra=None):
    from eval.rl_eval import write_results
    from eval.run_matrix import Outcome
    m = capped.shape[1]
    first = SPLITS[split][0]
    z = np.zeros(m, int)
    res = {r: Outcome(np.arange(first, first + m), [r] * m, capped[k] < 70, z.astype(bool),
                      (capped[k] * 2).astype(int), z, z, z, z, z, z, z)
           for k, r in enumerate(C.RADIOS)}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_results(path.parent, path.stem, res, {"split": split, "full_split": True, "drones": n,
                                                "size": size, "actions": "sampled", "seed": seed,
                                                "checkpoint_sha256": sha, **(extra or {})})


def _layout(root, n, size, f, b4, cemv, refs, split="test_fast"):
    from experiments.exp014_baselines import b4_expected_config
    base = root / f"n{n}_s{size}"
    for s in range(4):
        src = root / "g1t_sf" / f"seed{s}"
        src.mkdir(parents=True, exist_ok=True)
        (src / "done.json").write_text(json.dumps({"final_sha256": f"z{s}"}))
        z = base / "g1t_sf" / f"seed{s}"
        _eval(z / f"eval_{split}_sampled.npz", n, size, f[s] + 1, split, seed=s, sha=f"z{s}")
        (z / "done.json").write_text(json.dumps({"final_sha256": f"z{s}"}))
        d = base / "g1t_sf_ft" / f"seed{s}"
        _eval(d / f"eval_{split}_sampled.npz", n, size, f[s], split, seed=s, sha=f"f{s}")
        (d / "done.json").write_text(json.dumps({"final_sha256": f"f{s}"}))
        (d / "config.json").write_text(json.dumps({
            "init_sha256": f"z{s}", "budget": 300_000, "actor_freeze_updates": 5, "drones": n,
            "size": size, "flags": {k: True for k in SF + G1T}}))
    for s, v in enumerate(b4):
        d = base / "b4_sf" / f"seed{s}"
        _eval(d / f"eval_{split}_sampled.npz", n, size, v, split, seed=s, sha=f"b{s}")
        (d / "done.json").write_text(json.dumps({"final_sha256": f"b{s}"}))
        (d / "config.json").write_text(json.dumps({**b4_expected_config(n, size), "seed": s,
                                                   "device": "cuda"}))
    for p, v in refs.items():
        _eval(base / "scripted" / f"eval_{split}_{p}.npz", n, size, v, split)
    _eval(base / "scripted" / f"eval_{split}_b3_lookahead_rt.npz", n, size, cemv, split,
          extra={"policy_files": {f"weights/lookahead-n{n}-s{size}.npy": "h"}})


def _refs(base):
    return {p: base + 9 for p in ("b1_sweep", "b2_greedy", "b2_radio_greedy")}


def test_exp012_and_exp014_read_the_requested_split_only(tmp_path):
    from experiments import exp012_transfer as et
    from experiments import exp014_baselines as eb
    base = np.random.default_rng(0).uniform(15, 40, (5, 60))
    f = np.stack([base - 0.5] * 4)
    _layout(tmp_path, 4, 48, f, np.stack([base + 2] * 4), base + 3, _refs(base))
    s = et.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], "sampled", resamples=200, split="test_fast")
    assert s["4@48"]["arms"]["F"]["transfers"]
    e = eb.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], [0, 1, 2, 3], "sampled", resamples=200,
                     split="test_fast")
    assert e["4@48"]["F_vs_B4"]["F_better"] and e["4@48"]["F_vs_CEM"]["F_better"]
    assert "test_fast 600 missions" in eb.table(e, "sampled", [0, 1, 2, 3], [0, 1, 2, 3], "test_fast")
    with pytest.raises(FileNotFoundError):                    # no validation files in this layout
        et.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], "sampled", resamples=50)


def test_split_checks_refuse_a_file_from_another_split(tmp_path):
    """A test_fast file name whose header says validation (or the reverse) is refused, for the
    learned arms, B4 and the CEM."""
    from experiments import exp012_transfer as et
    from experiments import exp014_baselines as eb
    base = np.full((5, 30), 20.0)
    _layout(tmp_path, 4, 48, np.stack([base] * 4), np.stack([base] * 4), base, _refs(base))
    rung = tmp_path / "n4_s48"
    for target, call in [
        (rung / "g1t_sf_ft" / "seed0" / "eval_test_fast_sampled.npz",
         lambda: et.load_rung(tmp_path, 4, 48, [0, 1, 2, 3], "sampled", "test_fast")),
        (rung / "b4_sf" / "seed1" / "eval_test_fast_sampled.npz",
         lambda: eb.load_b4(rung, 4, 48, [0, 1, 2, 3], "sampled", "test_fast")),
        (rung / "scripted" / "eval_test_fast_b3_lookahead_rt.npz",
         lambda: eb.load_cem(rung, 4, 48, "test_fast"))]:
        from eval.rl_eval import read_results, write_results
        header, arrays = read_results(target)
        backup = target.read_bytes(), target.with_suffix(".json").read_bytes()
        seed = header.get("seed")
        sha = header.get("checkpoint_sha256")
        extra = {"policy_files": header["policy_files"]} if "policy_files" in header else None
        _eval(target, 4, 48, np.asarray(arrays["capped_s"], float), "validation", seed=seed,
              sha=sha, extra=extra)
        with pytest.raises(SystemExit, match="full test_fast split"):
            call()
        target.write_bytes(backup[0])
        target.with_suffix(".json").write_bytes(backup[1])
        call()                                                # restored: accepted again


# ---- EXP-015 B: radio rules ---------------------------------------------------------------------
def _radio_layout(root, f_by_seed, cem):
    refs = _refs(cem)
    _layout(root, 4, 48, f_by_seed, np.stack([cem + 2] * 4), cem, refs)


def test_interaction_is_off_gap_minus_mean_radio_on_gap():
    from experiments.exp015_radio import interaction
    f = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0]])
    c = np.zeros_like(f)
    on = [i for i in range(5) if i != OFF]
    expect = f[OFF] - f[on].mean(0)
    assert np.allclose(interaction(f, c, OFF, on), expect)
    assert np.allclose(interaction(f + 3, c + 3, OFF, on), expect)      # only differences matter


def test_hr1_hr2_communication_dependent_case(tmp_path):
    """F faster than CEM with radio, slower without: CEM faster off (HR1) and dependence (HR2)."""
    from experiments import exp015_radio as er
    rng = np.random.default_rng(1)
    cem = rng.uniform(10, 20, (5, 400))
    f = np.stack([cem.copy() for _ in range(4)])
    on = [i for i in range(5) if i != OFF]
    for k in range(4):
        f[k, on] -= 1.0 + 0.1 * k
        f[k, OFF] += 1.0 + 0.1 * k
    f += rng.normal(0, 0.5, f.shape)
    _radio_layout(tmp_path, f, cem)
    s = er.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], "sampled", "test_fast", resamples=300)["4@48"]
    assert s["HR1"]["CEM_faster"] and not s["HR1"]["F_faster"] and s["HR1"]["F_seeds_above_CEM"] == 4
    assert s["HR2"]["depends_on_communication"] and not s["HR2"]["reverse"]
    assert s["HR2"]["diff"] == pytest.approx(2.3, abs=0.2)
    assert s["HR1"]["low_bonf"] < s["HR1"]["low"] and s["HR1"]["high_bonf"] > s["HR1"]["high"]
    assert s["per_radio"]["off"]["diff"] == pytest.approx(s["HR1"]["diff"])


def test_hr1_needs_every_seed_and_hr2_reverse(tmp_path):
    """Interval above 0 but one F seed below CEM off: not 'CEM faster'. A uniform F gain that is
    larger without radio: HR2 reverse, not dependence."""
    from experiments import exp015_radio as er
    rng = np.random.default_rng(2)
    cem = rng.uniform(10, 20, (5, 400))
    f = np.stack([cem.copy() for _ in range(4)])
    f[:3, OFF] += 1.5
    f[3, OFF] -= 0.2                                          # one seed faster than CEM off
    f[:, [i for i in range(5) if i != OFF]] -= 0.0
    f[:, OFF] += rng.normal(0, 0.2, (4, 400))
    _radio_layout(tmp_path, f, cem)
    s = er.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], "sampled", "test_fast", resamples=300)["4@48"]
    assert s["HR1"]["low"] > 0 and s["HR1"]["F_seeds_above_CEM"] == 3 and not s["HR1"]["CEM_faster"]
    assert s["HR2"]["low"] > 0 and s["HR2"]["F_seeds_positive"] == 3
    assert not s["HR2"]["depends_on_communication"]          # seed rule fails

    root2 = tmp_path / "b"
    g = np.stack([cem.copy() for _ in range(4)]) - 0.5
    g[:, OFF] -= 1.5 + rng.uniform(0, 0.1, (4, 1))
    _radio_layout(root2, g, cem)
    s2 = er.summarise(root2, [(4, 48)], [0, 1, 2, 3], "sampled", "test_fast", resamples=300)["4@48"]
    assert s2["HR1"]["F_faster"] and not s2["HR1"]["CEM_faster"]
    assert s2["HR2"]["reverse"] and not s2["HR2"]["depends_on_communication"]


def test_hr_no_difference_and_exploratory_banner(tmp_path):
    from experiments import exp015_radio as er
    rng = np.random.default_rng(3)
    cem = rng.uniform(10, 20, (5, 300))
    noise = rng.normal(0, 3, (5, 300))
    noise -= noise.mean(axis=1, keepdims=True)
    f = np.stack([cem + noise] * 4)
    _radio_layout(tmp_path, f, cem)
    s = er.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], "sampled", "test_fast", resamples=300)
    r = s["4@48"]
    assert not (r["HR1"]["CEM_faster"] or r["HR1"]["F_faster"])
    assert not (r["HR2"]["depends_on_communication"] or r["HR2"]["reverse"])
    assert "EXPLORATORY" not in er.table(s, "sampled", "test_fast")
    assert er.table(s, "sampled", "validation").startswith("**EXPLORATORY")


def test_radio_analysis_refuses_mismatched_missions(tmp_path):
    from experiments import exp015_radio as er
    cem = np.full((5, 40), 15.0)
    _radio_layout(tmp_path, np.stack([cem] * 4), cem)
    p = tmp_path / "n4_s48" / "scripted" / "eval_test_fast_b3_lookahead_rt.npz"
    _eval(p, 4, 48, np.full((5, 41), 15.0), "test_fast",
          extra={"policy_files": {"weights/lookahead-n4-s48.npy": "h"}})
    with pytest.raises(SystemExit, match="missions"):
        er.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], "sampled", "test_fast", resamples=50)


# ---- Gate T attempt 2: eval.compare --eval-commit (the H4 command at a later evaluation commit) ---
NEW = "e" * 40


def _h4_rung(root, monkeypatch, eval_commit=NEW):
    from tests import test_map_size as tms
    monkeypatch.setitem(tms.HEADER, "provenance", {"git_commit": eval_commit})
    return tms._compare_rung(root)                 # training manifests stay at tms.COMMIT


def _h4_load(rung, eval_commit=None, parent=None):
    import argparse
    from eval import compare
    args = argparse.Namespace(root=str(rung), methods=["g1t_sf", "g1t_sf_ft"], seeds=[0, 1, 2, 3],
                              split="validation", actions="sampled", scripted=str(rung / "scripted"),
                              policies=["b1_sweep", "b2_greedy", "b2_radio_greedy"],
                              baseline="g1t_sf", parent_commit=parent, eval_commit=eval_commit)
    return compare.load(args)


def test_compare_refuses_a_later_evaluation_commit_without_the_flag(tmp_path, monkeypatch):
    from eval import compare
    rung = _h4_rung(tmp_path, monkeypatch)
    with pytest.raises(compare.CompareError, match="different git commits"):
        _h4_load(rung)


def test_compare_eval_commit_accepts_one_later_evaluation_commit(tmp_path, monkeypatch):
    from eval import compare
    from tests.test_map_size import COMMIT
    rung = _h4_rung(tmp_path, monkeypatch)
    monkeypatch.setattr(compare, "_git_is_ancestor", lambda old, new: (old, new) == (COMMIT, NEW))
    *_, commits = _h4_load(rung, eval_commit=NEW)
    assert commits == sorted([COMMIT, NEW])
    with pytest.raises(compare.CompareError, match="another commit"):
        _h4_load(rung, eval_commit="f" * 40)                      # evaluations are not from it
    with pytest.raises(compare.CompareError, match="cannot be combined"):
        _h4_load(rung, eval_commit=NEW, parent=[COMMIT])
    monkeypatch.setattr(compare, "_git_is_ancestor", lambda old, new: False)
    with pytest.raises(compare.CompareError, match="not ancestors"):
        _h4_load(rung, eval_commit=NEW)


def test_check_eval_commit_rules():
    from eval import compare
    yes = lambda old, new: True  # noqa: E731
    train = {"a/seed0": ["t" * 40], "b/seed0": ["t" * 40]}
    evals = {"a/seed0": NEW, "b/seed0": NEW, "scripted/b1_sweep": NEW}
    assert compare.check_eval_commit(train, evals, NEW, yes) == sorted(["t" * 40, NEW])
    with pytest.raises(compare.CompareError, match="different git commits"):   # training must agree
        compare.check_eval_commit({**train, "b/seed0": ["u" * 40]}, evals, NEW, yes)
    with pytest.raises(compare.CompareError, match="another commit"):          # one scripted off
        compare.check_eval_commit(train, {**evals, "scripted/b1_sweep": "t" * 40}, NEW, yes)
    with pytest.raises(compare.CompareError, match="another commit"):          # missing commit
        compare.check_eval_commit(train, {**evals, "a/seed0": None}, NEW, yes)
    with pytest.raises(compare.CompareError, match="no git commit"):           # no training manifest
        compare.check_eval_commit({**train, "a/seed0": [None]}, evals, NEW, yes)
    with pytest.raises(compare.CompareError, match="40-character"):
        compare.check_eval_commit(train, evals, NEW[:12], yes)


def test_git_is_ancestor_on_this_repository():
    from eval.compare import _git_is_ancestor
    import subprocess
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert _git_is_ancestor("57799cb", head) and not _git_is_ancestor(head, "57799cb")


# ---- Gate T attempt 2: mirror rules of HR1 / HR2 and the main() settings -----------------------
def test_hr1_f_faster_needs_every_seed(tmp_path):
    """M11: interval below 0 but one F seed above CEM off: neither decision."""
    from experiments import exp015_radio as er
    rng = np.random.default_rng(4)
    cem = rng.uniform(10, 20, (5, 400))
    f = np.stack([cem.copy() for _ in range(4)])
    f[:3, OFF] -= 1.5
    f[3, OFF] += 0.2
    f[:, OFF] += rng.normal(0, 0.2, (4, 400))
    _radio_layout(tmp_path, f, cem)
    s = er.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], "sampled", "test_fast", resamples=300)["4@48"]
    assert s["HR1"]["high"] < 0 and s["HR1"]["F_seeds_above_CEM"] == 1
    assert not s["HR1"]["F_faster"] and not s["HR1"]["CEM_faster"]


def test_hr2_reverse_needs_every_seed(tmp_path):
    """M13: interval of D below 0 but one seed's D above 0: neither decision."""
    from experiments import exp015_radio as er
    rng = np.random.default_rng(5)
    cem = rng.uniform(10, 20, (5, 400))
    f = np.stack([cem.copy() for _ in range(4)])
    f[:3, OFF] -= 1.5
    f[3, OFF] += 0.2
    f[:, OFF] += rng.normal(0, 0.2, (4, 400))
    _radio_layout(tmp_path, f, cem)
    s = er.summarise(tmp_path, [(4, 48)], [0, 1, 2, 3], "sampled", "test_fast", resamples=300)["4@48"]
    assert s["HR2"]["high"] < 0 and s["HR2"]["F_seeds_positive"] == 1
    assert not s["HR2"]["reverse"] and not s["HR2"]["depends_on_communication"]


def test_radio_main_uses_10000_resamples_and_seed_0(tmp_path, monkeypatch):
    """M20 / M21: the pre-registered bootstrap settings reach paired_difference from main()."""
    from experiments import exp015_radio as er
    cem = np.random.default_rng(6).uniform(10, 20, (5, 30))
    _radio_layout(tmp_path, np.stack([cem] * 4), cem)
    seen = []
    real = er.paired_difference

    def spy(a, b, resamples=10_000, seed=0, level=0.95):
        seen.append((resamples, seed))
        return real(a, b, 50, seed, level)
    monkeypatch.setattr(er, "paired_difference", spy)
    er.main(["--root", str(tmp_path), "--rungs", "4@48"])
    assert seen and set(seen) == {(10_000, 0)}


def test_split_check_refuses_mission_ids_outside_the_split(tmp_path):
    """Gate T note: a file whose header says test_fast but whose missions are validation ids."""
    from experiments import exp012_transfer as et
    base = np.full((5, 30), 20.0)
    _layout(tmp_path, 4, 48, np.stack([base] * 4), np.stack([base] * 4), base, _refs(base))
    from eval.rl_eval import write_results
    from eval.run_matrix import Outcome
    target = tmp_path / "n4_s48" / "g1t_sf_ft" / "seed0"
    z = np.zeros(30, int)
    res = {r: Outcome(np.arange(20_000_000, 20_000_030), [r] * 30, np.ones(30, bool), z.astype(bool),
                      np.full(30, 40), z, z, z, z, z, z, z) for r in C.RADIOS}
    write_results(target, "eval_test_fast_sampled", res, {
        "split": "test_fast", "full_split": True, "drones": 4, "size": 48, "actions": "sampled",
        "seed": 0, "checkpoint_sha256": "f0"})
    with pytest.raises(SystemExit, match="outside the test_fast range"):
        et.load_rung(tmp_path, 4, 48, [0, 1, 2, 3], "sampled", "test_fast")


# ---- owed after EXP-015 (Gate T attempt 2 notes 1-2; tests only) --------------------------------
def test_git_is_ancestor_false_for_an_unknown_commit():
    """E08: a git error (unknown commit) is not 'is an ancestor'."""
    from eval.compare import _git_is_ancestor
    import subprocess
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert not _git_is_ancestor("0" * 40, head)


def _rewrite_commit(npz, commit):
    from eval.rl_eval import read_results
    header, arrays = read_results(npz)
    header["provenance"] = {**(header.get("provenance") or {}), "git_commit": commit}
    np.savez_compressed(npz, header=np.array(json.dumps(header)), **arrays)


@pytest.mark.parametrize("which", ["scripted/b2_greedy", "g1t_sf_ft/seed2"])
def test_eval_commit_reads_each_evaluation_commit_from_its_file(tmp_path, monkeypatch, which):
    """E11 / E12: one scripted or one RL evaluation at another commit is refused under --eval-commit
    (the commit is read from each file, scripted references included)."""
    from eval import compare
    from tests.test_map_size import COMMIT
    rung = _h4_rung(tmp_path, monkeypatch)
    monkeypatch.setattr(compare, "_git_is_ancestor", lambda old, new: True)
    _h4_load(rung, eval_commit=NEW)
    label, _, name = which.partition("/")
    npz = (rung / "scripted" / f"eval_validation_{name}.npz" if label == "scripted"
           else rung / label / name / "eval_validation_sampled.npz")
    _rewrite_commit(npz, COMMIT)
    with pytest.raises(compare.CompareError, match="another commit"):
        _h4_load(rung, eval_commit=NEW)


def test_split_check_refuses_an_id_equal_to_the_upper_bound(tmp_path):
    """E15: the split range is half-open; an id equal to its upper end is outside."""
    from experiments import exp012_transfer as et
    arrays = {"ids": np.array([30_000_000, 30_000_600]), "radios": np.array(list(C.RADIOS))}
    header = {"drones": 4, "size": 48, "split": "test_fast", "full_split": True}
    with pytest.raises(SystemExit, match="outside the test_fast range"):
        et._check("x", header, arrays, 4, 48, None, "test_fast")
    et._check("x", header, {**arrays, "ids": np.array([30_000_000, 30_000_599])}, 4, 48, None,
              "test_fast")
