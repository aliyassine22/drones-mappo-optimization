"""Evaluation integrity: claim direction, two-level bootstrap, per-mission outputs, ledger."""
import numpy as np
import pytest

from eval.bootstrap import (Interval, claim_supported, paired_difference, seeds_agreeing,
                            two_level_difference)


# ---- claim direction -------------------------------------------------------------------
def test_significant_loss_is_not_a_supported_gain():
    """Capped time 2 s worse in every seed: the interval excludes zero, but on the wrong side."""
    rng = np.random.default_rng(3)
    base = rng.normal(20, 5, (5, 300))
    worse = np.stack([base + 2 + rng.normal(0, 1, (5, 300)) for _ in range(5)])
    i = two_level_difference(worse, base, resamples=2000)
    assert i.excludes_zero and i.low > 0
    agree, n = seeds_agreeing(worse, base, better="lower")
    assert (agree, n) == (0, 5)
    assert not claim_supported(i, agree, n, better="lower")
    # Even with a wrongly computed agreement count the interval side alone refuses it.
    assert not claim_supported(i, 5, 5, better="lower")
    # The same numbers are a supported gain for a higher-is-better metric.
    agree_h, _ = seeds_agreeing(worse, base, better="higher")
    assert agree_h == 5 and claim_supported(i, agree_h, n, better="higher")


def test_detection_loss_is_not_a_supported_gain():
    i = Interval(-0.05, -0.08, -0.02)          # detection fell significantly
    assert not claim_supported(i, 5, 5, better="higher")
    assert claim_supported(i, 5, 5, better="lower")


def test_direction_must_be_named():
    with pytest.raises(ValueError):
        claim_supported(Interval(-1, -2, -0.5), 5, 5, better="down")
    with pytest.raises(TypeError):
        claim_supported(Interval(-1, -2, -0.5), 5, 5)   # no default direction
    with pytest.raises(ValueError):
        seeds_agreeing(np.zeros((2, 5, 4)), np.zeros((5, 4)), better="")


def test_seed_agreement_counts_only_the_improving_side():
    base = np.zeros((5, 40))
    seeds = np.stack([np.full((5, 40), v) for v in (-2, -1, 0.0, 0.5, -2)])
    assert seeds_agreeing(seeds, base, better="lower") == (3, 5)    # 0.0 is not a gain
    assert seeds_agreeing(seeds, base, better="higher") == (1, 5)
    # A 3-D baseline is averaged over its seeds, not paired by seed index.
    base3 = np.stack([np.full((5, 40), v) for v in (-1, 1, -1, 1, 0)])
    assert seeds_agreeing(seeds, base3, better="lower") == (3, 5)


def test_claim_needs_four_of_five_seeds():
    i = Interval(-1.5, -2.0, -1.0)
    assert claim_supported(i, 4, 5, better="lower") and not claim_supported(i, 3, 5, better="lower")


# ---- two-level bootstrap ---------------------------------------------------------------
def test_two_level_point_estimate_and_known_shift():
    rng = np.random.default_rng(4)
    base = rng.normal(20, 5, (5, 400))
    a = np.stack([base - 1 + rng.normal(0, 0.5, (5, 400)) for _ in range(5)])
    i = two_level_difference(a, base, resamples=2000)
    assert i.mean == pytest.approx(a.mean() - base.mean())
    assert i.low < -1 < i.high and i.high < 0


def test_two_level_is_wider_than_mission_level_when_seeds_vary():
    """Seed-to-seed variation must widen the interval (mission-only CIs ignore it)."""
    rng = np.random.default_rng(5)
    base = rng.normal(20, 5, (5, 300))
    offsets = np.array([-3.0, 1.0, -2.0, 2.0, 0.0])
    a = np.stack([base + o + rng.normal(0, 0.3, (5, 300)) for o in offsets])
    two = two_level_difference(a, base, resamples=3000)
    one = paired_difference(a.mean(0), base, resamples=3000)
    assert (two.high - two.low) > 3 * (one.high - one.low)
    assert not two.excludes_zero


def test_two_level_without_seed_variation_matches_mission_level():
    rng = np.random.default_rng(6)
    base = rng.normal(20, 5, (5, 200))
    a = np.repeat((base - 0.5 + rng.normal(0, 1, (5, 200)))[None], 5, axis=0)
    two = two_level_difference(a, base, resamples=4000, seed=1)
    one = paired_difference(a[0], base, resamples=4000, seed=1)
    assert two.mean == pytest.approx(one.mean)
    assert (two.high - two.low) == pytest.approx(one.high - one.low, rel=0.1)


def test_two_level_pairs_missions_across_methods():
    """Mission difficulty shared by both methods cancels: the interval is tight."""
    rng = np.random.default_rng(7)
    hard = rng.normal(0, 20, (1, 300))          # large shared mission effect
    a = np.stack([np.repeat(hard, 5, 0) - 1 + rng.normal(0, 0.1, (5, 300)) for _ in range(3)])
    b = np.stack([np.repeat(hard, 5, 0) + rng.normal(0, 0.1, (5, 300)) for _ in range(3)])
    i = two_level_difference(a, b, resamples=2000)
    assert i.high - i.low < 0.1 and i.low < -1 < i.high


def test_two_level_clusters_by_mission_and_is_reproducible():
    rng = np.random.default_rng(8)
    d = rng.normal(0, 3, (3, 1, 200))
    once = two_level_difference(d, np.zeros((1, 200)), resamples=2000)
    five = two_level_difference(np.repeat(d, 5, axis=1), np.zeros((5, 200)), resamples=2000)
    assert (five.low, five.high) == pytest.approx((once.low, once.high), rel=1e-9)
    again = two_level_difference(d, np.zeros((1, 200)), resamples=2000)
    assert (again.low, again.high) == (once.low, once.high)


def test_two_level_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        two_level_difference(np.zeros((2, 5, 10)), np.zeros((5, 11)))
    with pytest.raises(ValueError):
        two_level_difference(np.zeros((5, 10)), np.zeros((5, 10)))


# ---- ledger ----------------------------------------------------------------------------
def _header(split="test_fast", full=True, limit=None):
    return {"kind": "rl", "split": split, "full_split": full, "limit": limit, "actions": "sampled",
            "checkpoint_sha256": "ab" * 32}


def test_ledger_refuses_a_second_test_evaluation(tmp_path):
    from eval import ledger
    path = tmp_path / "ledger.jsonl"
    start = ledger.begin(_header(), "ab" * 32, path=path)
    ledger.finish(start, {"output": "x.npz"}, path=path)
    with pytest.raises(ledger.LedgerRefusal):
        ledger.begin(_header(), "ab" * 32, path=path)
    ledger.begin(_header("test_bullet"), "ab" * 32, path=path)          # other split is fine
    ledger.begin(_header(), "cd" * 32, path=path)                       # other checkpoint too
    again = ledger.begin(_header(), "ab" * 32, reuse_test=True, path=path)
    assert again["reuse_test_flag"] and again["reuses_test"] and again["prior_uses"] == 1
    rows = ledger.entries(path)
    assert [r["event"] for r in rows] == ["start", "done", "start", "start", "start"]


def test_ledger_counts_a_crashed_test_evaluation_as_a_use(tmp_path):
    from eval import ledger
    path = tmp_path / "ledger.jsonl"
    ledger.begin(_header(), "ab" * 32, path=path)                       # never finished
    with pytest.raises(ledger.LedgerRefusal):
        ledger.begin(_header(), "ab" * 32, path=path)


def test_ledger_requires_the_full_test_split(tmp_path):
    from eval import ledger
    path = tmp_path / "ledger.jsonl"
    for h in (_header(full=False), _header(limit=10)):
        with pytest.raises(ledger.LedgerRefusal):
            ledger.begin(h, "ab" * 32, path=path)
    assert ledger.entries(path) == []


def test_ledger_never_refuses_validation(tmp_path):
    from eval import ledger
    path = tmp_path / "ledger.jsonl"
    for _ in range(3):
        row = ledger.begin(_header("validation", full=False, limit=5), "ab" * 32, path=path)
    assert row["prior_uses"] == 2 and not row["reuses_test"]
    assert len(ledger.entries(path)) == 3


# ---- rl_eval command line --------------------------------------------------------------
def make_run(folder, particles=64, method="mappo", seed=0, final=True):
    """An untrained run folder: config.json and a checkpoint saved by the Trainer (no training)."""
    import json
    from dataclasses import asdict
    from algos.mappo import Config, Trainer
    cfg = Config(method=method, seed=seed, missions=4, particles=particles, device="cpu")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(asdict(cfg), default=list), encoding="utf-8")
    Trainer(cfg).save(folder / ("final.pt" if final else "checkpoint.pt"))
    return folder


@pytest.fixture
def ledger_path(tmp_path, monkeypatch):
    from eval import ledger
    path = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(ledger, "LEDGER", path)
    return path


def test_physics_follows_the_split():
    from eval.rl_eval import physics_for
    assert physics_for("test_bullet") == "bullet" and physics_for("legacy") == "bullet"
    assert physics_for("validation") == "fast" and physics_for("test_fast") == "fast"
    with pytest.raises(ValueError):
        physics_for("train")


def test_rl_eval_requires_the_action_rule(tmp_path, ledger_path):
    from eval.rl_eval import main
    run = make_run(tmp_path / "run")
    with pytest.raises(SystemExit):
        main([str(run), "--split", "validation", "--limit", "2", "--device", "cpu"])


def test_rl_eval_does_not_fall_back_to_a_mid_training_checkpoint(tmp_path, ledger_path):
    from eval.rl_eval import main
    run = make_run(tmp_path / "run", final=False)
    with pytest.raises(SystemExit, match="final.pt"):
        main([str(run), "--split", "validation", "--actions", "mode", "--limit", "2",
              "--device", "cpu"])
    assert not ledger_path.exists()


def test_rl_eval_forbids_limit_on_test_splits(tmp_path, ledger_path):
    from eval.rl_eval import main
    run = make_run(tmp_path / "run")
    for split in ("test_fast", "test_bullet"):
        with pytest.raises(SystemExit, match="limit"):
            main([str(run), "--split", split, "--actions", "sampled", "--limit", "2",
                  "--device", "cpu"])
    assert not ledger_path.exists()


def test_rl_eval_refuses_a_checkpoint_from_another_config(tmp_path, ledger_path):
    import json
    from eval.rl_eval import main
    run = make_run(tmp_path / "run", particles=64)
    cfg = json.loads((run / "config.json").read_text())
    cfg["particles"] = 128
    (run / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match="particles"):
        main([str(run), "--split", "validation", "--actions", "mode", "--limit", "2",
              "--device", "cpu"])


@pytest.mark.parametrize("actions", ["sampled", "mode"])
def test_rl_eval_writes_header_and_per_mission_arrays(tmp_path, ledger_path, monkeypatch,
                                                      actions):
    import json
    import eval.rl_eval as rl
    from eval import ledger
    from eval.provenance import file_sha256
    from sim.constants import RADIOS
    seen = []
    real = rl.ActorPolicy

    def spy(actor, n, **kw):
        seen.append(kw)
        return real(actor, n, **kw)

    monkeypatch.setattr(rl, "ActorPolicy", spy)
    run = make_run(tmp_path / "run", particles=64)
    rl.main([str(run), "--split", "validation", "--actions", actions, "--limit", "3",
             "--device", "cpu", "--batch", "2"])
    assert seen and all(kw["particles"] == 64 and kw["greedy"] == (actions == "mode")
                        for kw in seen)
    doc = json.loads((run / f"eval_validation_{actions}.json").read_text())
    h = doc["header"]
    assert h["checkpoint_sha256"] == file_sha256(run / "final.pt")
    assert (h["split"], h["id_first"], h["id_last"], h["missions"], h["limit"]) == \
        ("validation", 20_000_000, 20_000_002, 3, 3)
    assert not h["full_split"] and h["actions"] == actions and h["physics"] == "fast"
    assert h["difficulty"] == "standard" and h["particles"] == 64 and h["batch"] == 2
    assert h["provenance"]["checkpoint_sha256"] == h["checkpoint_sha256"]
    header, arrays = rl.read_results(run / f"eval_validation_{actions}.npz")
    assert header["checkpoint_sha256"] == h["checkpoint_sha256"]
    assert list(arrays["radios"]) == list(RADIOS)
    assert list(arrays["ids"]) == [20_000_000, 20_000_001, 20_000_002]
    for k in rl.FIELDS:
        assert arrays[k].shape == (5, 3), k
    assert np.allclose(arrays["capped_s"], arrays["time"] * 0.5)
    for i, r in enumerate(RADIOS):     # the summary is recomputable from the arrays
        assert doc["summary"][r]["capped_s"] == pytest.approx(arrays["capped_s"][i].mean())
        assert doc["summary"][r]["detection"] == pytest.approx(arrays["found"][i].mean())
    rows = ledger.entries(ledger_path)
    assert [r["event"] for r in rows] == ["start", "done"]
    assert rows[0]["key"] == ledger.method_key(h["checkpoint_sha256"], h)
    assert rows[0]["key"].startswith(h["checkpoint_sha256"] + f"|{actions}|standard|n3|s42")
    assert rows[0]["actions"] == actions


# ---- scripted references ---------------------------------------------------------------
def test_scripted_eval_writes_every_policy_on_the_same_missions(tmp_path, ledger_path):
    import json
    from eval import ledger
    from eval.rl_eval import read_results
    from eval.run_matrix import run
    from eval.scripted_eval import DEFAULT, main
    from baselines.scripted import Sweep
    out = tmp_path / "scripted"
    main(["--split", "validation", "--out", str(out), "--limit", "2", "--batch", "2"])
    ids = None
    for name in DEFAULT:
        header, arrays = read_results(out / f"eval_validation_{name}.npz")
        assert header["policy"] == name and header["missions"] == 2
        assert header["physics"] == "fast" and header["difficulty"] == "standard"
        assert arrays["capped_s"].shape == (5, 2)
        ids = arrays["ids"] if ids is None else ids
        assert np.array_equal(arrays["ids"], ids)
        assert json.loads((out / f"eval_validation_{name}.json").read_text())["header"][
            "policy_sha256"] == header["policy_sha256"]
    # B1 matches a direct run of the sweep on the same missions.
    _, sweep = read_results(out / "eval_validation_b1_sweep.npz")
    direct = run(ids, ["off"] * 2, Sweep)
    assert np.array_equal(sweep["time"][list(sweep["radios"]).index("off")], direct.time)
    assert len(ledger.entries(ledger_path)) == 2 * len(DEFAULT)
    keys = {r["key"] for r in ledger.entries(ledger_path)}
    assert len(keys) == len(DEFAULT)              # every policy has its own ledger key


def test_scripted_eval_refuses_limit_on_test(tmp_path, ledger_path):
    from eval.scripted_eval import main
    with pytest.raises(SystemExit, match="limit"):
        main(["--split", "test_fast", "--out", str(tmp_path), "--limit", "2"])


# ---- compare ---------------------------------------------------------------------------
RADIO_NAMES = ["off", "reliable", "scattered", "bursty", "range"]


def _write_eval(path, header, capped, rng):
    """A synthetic evaluation file in the rl_eval format; capped is (radios, missions)."""
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    r, m = capped.shape
    found = capped < 50
    arrays = {"ids": np.arange(20_000_000, 20_000_000 + m), "radios": np.array(RADIO_NAMES[:r]),
              "found": found, "crashed": np.zeros((r, m), bool), "time": capped * 2,
              "capped_s": capped, "returns": found * 1.0, "duplicate": np.zeros((r, m)),
              "searches": rng.integers(5, 20, (r, m)), "coverage": rng.random((r, m)),
              "sent": np.zeros((r, m)), "received": np.zeros((r, m)),
              "duplicate_scans": rng.integers(0, 5, (r, m))}
    base = {"split": "validation", "split_range": [20_000_000, 20_001_000],
            "id_first": 20_000_000, "id_last": 20_000_000 + m - 1, "missions": m,
            "full_split": False, "physics": "fast", "difficulty": "standard"}
    np.savez(path, header=np.array(json.dumps({**base, **header})), **arrays)


RL_BASE = {"batch": 100, "device": "cpu", "provenance": {"git_commit": "c0ffee" * 6 + "c0ff"}}
COMMIT = "c0ffee" * 6 + "c0ff"


def _prov(commit=COMMIT):
    return {"git_commit": commit, "git_dirty": False}


def _fake_root(tmp, shifts=None, missions=60, budget=3000):
    import json
    rng = np.random.default_rng(9)
    shifts = shifts or {"b4": 0.0, "b5": 3.0, "b6": -3.0}
    mission = rng.uniform(10, 40, missions)
    methods = {"b4": "mappo", "b5": "ippo", "b6": "shaping"}
    for m, shift in shifts.items():
        for s in range(5):
            d = tmp / "root" / m / f"seed{s}"
            capped = np.clip(mission + shift + rng.normal(0, 1, (5, missions)), 0, 50)
            _write_eval(d / "eval_validation_sampled.npz",
                        {"kind": "rl", "method": methods[m], "seed": s, "actions": "sampled",
                         "checkpoint_sha256": f"{m}{s}", "device": "cpu", "batch": 100,
                         "provenance": _prov()}, capped, rng)
            (d / "manifest_train.json").write_text(json.dumps(_prov()))
            (d / "config.json").write_text(json.dumps(
                {"method": methods[m], "seed": s, "budget": budget, "lr": 0.001, "device": "cuda"}))
            rows = [{"update": u, "steps": 100 * u, "kl": 0.01, "clipfrac": 0.1,
                     "explained_variance": u / 30, "entropy": 2.0 - u / 30} for u in range(1, 31)]
            # A run resumed from update 2 logs updates 3-4 again; the later rows are the real ones.
            rows[2:2] = [{**rows[2], "kl": 9.0}, {**rows[3], "kl": 9.0}]
            (d / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    from eval.scripted_eval import DEFAULT
    for p in DEFAULT:
        _write_eval(tmp / "scripted" / f"eval_validation_{p}.npz",
                    {"kind": "scripted", "policy": p, "actions": "deterministic",
                     "provenance": _prov()},
                    np.clip(mission[None].repeat(5, 0) + 5, 0, 50), rng)
    return tmp / "root", tmp / "scripted"


def _compare_args(root, scripted, out, methods=("b4", "b5", "b6")):
    return ["--root", str(root), "--methods", *methods, "--seeds", "0", "1", "2", "3", "4",
            "--baseline", "b4", "--actions", "sampled", "--scripted", str(scripted),
            "--out", str(out), "--resamples", "2000"]


def test_compare_claims_only_real_gains(tmp_path):
    import json
    from eval.compare import main
    root, scripted = _fake_root(tmp_path)
    main(_compare_args(root, scripted, tmp_path / "out"))
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    worse, better = s["differences"]["b5"]["capped_s"], s["differences"]["b6"]["capped_s"]
    assert worse["low"] > 0 and not worse["claim"] and worse["seeds_agreeing"] == 0
    assert better["high"] < 0 and better["claim"] and better["seeds_agreeing"] == 5
    assert s["methods"]["b4"]["capped_s"]["sd"] >= 0 and len(s["methods"]["b5"]["capped_s"][
        "per_seed"]) == 5
    sweep = s["scripted_vs_baseline"]["b1_sweep"]["capped_s"]
    assert sweep["low"] > 0 and not sweep["scripted_better"]
    assert s["baseline_beats_b1_sweep"] is True
    # Log rows are de-duplicated by update index, keeping the last row.
    d = s["diagnostics"]["b4/seed0"]
    assert d["updates"] == 30 and d["mean_kl"] == pytest.approx(0.01)
    assert d["gate4_failures"] == []
    assert d["ev_last10"] > d["ev_first10"] and d["clip_in_band"] == 1.0
    md = (tmp_path / "out" / "table.md").read_text(encoding="utf-8")
    assert "PARTIAL SPLIT" in md and "| b6 | capped_s | lower |" in md


def test_compare_lists_every_missing_file(tmp_path):
    from eval.compare import main
    root, scripted = _fake_root(tmp_path)
    (root / "b5" / "seed3" / "eval_validation_sampled.npz").unlink()
    (scripted / "eval_validation_b2_greedy.npz").unlink()
    with pytest.raises(SystemExit) as e:
        main(_compare_args(root, scripted, tmp_path / "out"))
    assert "b5" in str(e.value) and "b2_greedy" in str(e.value)
    assert not (tmp_path / "out").exists()


def test_compare_refuses_mixed_settings(tmp_path):
    from eval.compare import main
    root, scripted = _fake_root(tmp_path)
    rng = np.random.default_rng(0)
    f = root / "b6" / "seed2" / "eval_validation_sampled.npz"
    _write_eval(f, {**RL_BASE, "kind": "rl", "method": "shaping", "seed": 2, "actions": "mode",
                    "checkpoint_sha256": "x"}, np.full((5, 60), 20.0), rng)
    with pytest.raises(SystemExit, match="actions"):
        main(_compare_args(root, scripted, tmp_path / "out"))
    _write_eval(f, {**RL_BASE, "kind": "rl", "method": "shaping", "seed": 2, "actions": "sampled",
                    "checkpoint_sha256": "x", "physics": "bullet"}, np.full((5, 60), 20.0), rng)
    with pytest.raises(SystemExit, match="physics"):
        main(_compare_args(root, scripted, tmp_path / "out"))
    _write_eval(f, {**RL_BASE, "kind": "rl", "method": "ippo", "seed": 2, "actions": "sampled",
                    "checkpoint_sha256": "x"}, np.full((5, 60), 20.0), rng)
    with pytest.raises(SystemExit, match="ippo"):
        main(_compare_args(root, scripted, tmp_path / "out"))
    _write_eval(f, {**RL_BASE, "kind": "rl", "method": "shaping", "seed": 2, "actions": "sampled",
                    "checkpoint_sha256": "b60"}, np.full((5, 60), 20.0), rng)
    with pytest.raises(SystemExit, match="same checkpoint"):
        main(_compare_args(root, scripted, tmp_path / "out"))
    s = scripted / "eval_validation_b3_transit.npz"
    _write_eval(s, {"kind": "scripted", "policy": "b3_transit", "difficulty": "hard",
                    "provenance": RL_BASE["provenance"]},
                np.full((5, 60), 20.0), rng)
    _write_eval(f, {**RL_BASE, "kind": "rl", "method": "shaping", "seed": 2, "actions": "sampled",
                    "checkpoint_sha256": "x"}, np.full((5, 60), 20.0), rng)
    with pytest.raises(SystemExit, match="difficulty"):
        main(_compare_args(root, scripted, tmp_path / "out"))


def test_gate4_diagnostics_flag_failures():
    from eval.compare import diagnostics
    rows = [{"update": u, "steps": 100 * u, "kl": 0.05, "clipfrac": 0.5,
             "explained_variance": 0.5 - u / 100, "entropy": 0.05} for u in range(1, 21)]
    rows[5]["v_loss"] = float("nan")
    f = " | ".join(diagnostics(rows, budget=4000)["gate4_failures"])
    for text in ("KL", "clip", "explained variance", "entropy", "NaN", "budget"):
        assert text in f, text


# ---- refusals added after the EXP-001 pre-run QA (blocker 2, notes 3, 4, 8) ------------------
def _refusal(tmp_path, pattern):
    from eval.compare import main
    root, scripted = _fake_root(tmp_path)
    return root, scripted, lambda: pytest.raises(SystemExit, match=pattern)


def _rewrite_eval(root, m, s, header_extra, capped=None, ids=None):
    """Rewrite one RL evaluation with extra/overridden header keys (everything else as fake)."""
    f = root / m / f"seed{s}" / "eval_validation_sampled.npz"
    methods = {"b4": "mappo", "b5": "ippo", "b6": "shaping"}
    header = {**RL_BASE, "kind": "rl", "method": methods[m], "seed": s, "actions": "sampled",
              "checkpoint_sha256": f"{m}{s}", **header_extra}
    rng = np.random.default_rng(3)
    _write_eval(f, header, np.full((5, 60), 20.0) if capped is None else capped, rng)
    return f


def test_compare_refuses_other_missions_or_radios(tmp_path):
    """Kills the mutant that drops the mission-id / radio equality check in check_same."""
    import json
    from eval.compare import main
    root, scripted = _fake_root(tmp_path)
    f = _rewrite_eval(root, "b5", 1, {})
    with np.load(f, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["ids"] = arrays["ids"] + 1                       # same header, other missions
    np.savez(f, **arrays)
    with pytest.raises(SystemExit, match="other missions or radios"):
        main(_compare_args(root, scripted, tmp_path / "out"))
    arrays["ids"] = arrays["ids"] - 1
    arrays["radios"] = arrays["radios"][::-1].copy()        # same missions, other radio order
    np.savez(f, **arrays)
    with pytest.raises(SystemExit, match="other missions or radios"):
        main(_compare_args(root, scripted, tmp_path / "out"))


def test_compare_detection_is_a_higher_is_better_metric(tmp_path):
    """Kills the mutant that flips detection's direction to "lower"."""
    import json
    from eval.compare import METRICS, main
    assert METRICS["detection"][1] == "higher" and METRICS["capped_s"][1] == "lower"
    root, scripted = _fake_root(tmp_path)
    for seed in range(5):    # b4 finds half the missions, b6 all of them, b5 none
        _rewrite_eval(root, "b4", seed, {}, np.where(np.arange(60) < 30, 50.0, 20.0)[None].repeat(5, 0))
        _rewrite_eval(root, "b5", seed, {}, np.full((5, 60), 50.0))
        _rewrite_eval(root, "b6", seed, {}, np.full((5, 60), 20.0))
    main(_compare_args(root, scripted, tmp_path / "out"))
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    for m in ("b5", "b6"):
        assert s["differences"][m]["detection"]["better"] == "higher"
        assert s["differences"][m]["capped_s"]["better"] == "lower"
    # b6 is faster (shift -3) so it finds more targets: a gain, claimed only in the higher direction
    assert s["differences"]["b6"]["detection"]["diff"] > 0 and s["differences"]["b6"]["detection"]["claim"]
    assert s["differences"]["b5"]["detection"]["diff"] < 0 and not s["differences"]["b5"]["detection"]["claim"]
    assert all(v["better"] == "higher" for v in
               [s["scripted_vs_baseline"]["b1_sweep"]["detection"]])


@pytest.mark.parametrize("key,value", [("batch", 50), ("device", "cuda")])
def test_compare_refuses_other_batch_or_device(tmp_path, key, value):
    from eval.compare import main
    root, scripted = _fake_root(tmp_path)
    _rewrite_eval(root, "b6", 4, {key: value})
    with pytest.raises(SystemExit, match=key):
        main(_compare_args(root, scripted, tmp_path / "out"))


def test_compare_refuses_runs_from_different_commits(tmp_path):
    import json
    from eval.compare import main
    root, scripted = _fake_root(tmp_path)
    other = "deadbeef" * 5
    # (a) a train manifest (e.g. a resume on a later commit)
    (root / "b5" / "seed2" / "manifest_train_1.json").write_text(json.dumps({"git_commit": other}))
    with pytest.raises(SystemExit, match="different git commits") as e:
        main(_compare_args(root, scripted, tmp_path / "out"))
    assert other in str(e.value) and COMMIT in str(e.value) and "b5/seed2" in str(e.value)
    (root / "b5" / "seed2" / "manifest_train_1.json").unlink()
    main(_compare_args(root, scripted, tmp_path / "out"))          # back to one commit: fine
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["git_commits"] == [COMMIT]
    # (b) an evaluation header
    _rewrite_eval(root, "b6", 0, {"provenance": {"git_commit": other}})
    with pytest.raises(SystemExit, match="different git commits"):
        main(_compare_args(root, scripted, tmp_path / "out"))
    _rewrite_eval(root, "b6", 0, {})
    # (c) a scripted reference
    rng = np.random.default_rng(0)
    _write_eval(scripted / "eval_validation_b1_sweep.npz",
                {"kind": "scripted", "policy": "b1_sweep", "actions": "deterministic",
                 "provenance": {"git_commit": other}}, np.full((5, 60), 20.0), rng)
    with pytest.raises(SystemExit, match="scripted/b1_sweep"):
        main(_compare_args(root, scripted, tmp_path / "out"))


def test_compare_refuses_runs_without_a_recorded_commit(tmp_path):
    from eval.compare import main
    root, scripted = _fake_root(tmp_path)
    (root / "b4" / "seed1" / "manifest_train.json").unlink()
    with pytest.raises(SystemExit, match="no git commit recorded") as e:
        main(_compare_args(root, scripted, tmp_path / "out"))
    assert "b4/seed1" in str(e.value)


def test_compare_refuses_configs_that_differ_beyond_method_seed_device(tmp_path):
    import json
    from eval.compare import ALLOWED_CONFIG_DIFFERENCES, main
    assert ALLOWED_CONFIG_DIFFERENCES == ("method", "seed", "device", "flags")
    root, scripted = _fake_root(tmp_path)
    cfg_path = root / "b5" / "seed3" / "config.json"
    cfg = json.loads(cfg_path.read_text())
    # device (and method/seed, which differ already) may differ
    cfg_path.write_text(json.dumps({**cfg, "device": "cpu"}))
    main(_compare_args(root, scripted, tmp_path / "out"))
    for key, value in (("lr", 0.0003), ("budget", 6000), ("shaping_coef", 0.0), ("extra_key", 1)):
        cfg_path.write_text(json.dumps({**cfg, key: value}))
        with pytest.raises(SystemExit, match="training configs differ") as e:
            main(_compare_args(root, scripted, tmp_path / "out"))
        assert key in str(e.value) and "b5/seed3" in str(e.value)
    cfg_path.write_text(json.dumps({k: v for k, v in cfg.items() if k != "lr"}))   # key missing
    with pytest.raises(SystemExit, match="lr"):
        main(_compare_args(root, scripted, tmp_path / "out"))


def test_compare_allows_only_the_flags_to_differ_for_an_increment(tmp_path):
    """Flags may differ between labels, but each label must hold exactly its own flags (QA G1 r2)."""
    import json
    import eval.compare as cmp
    from eval.compare import main
    root, scripted = _fake_root(tmp_path)
    cfg_path = root / "b5" / "seed3" / "config.json"
    cfg = json.loads(cfg_path.read_text())
    flags = {**cfg.get("flags", {}), "reward.expected_detection": True}
    cfg_path.write_text(json.dumps({**cfg, "flags": flags}))
    with pytest.raises(SystemExit, match="label b5 requires"):     # b5 must not hold a G1 run
        main(_compare_args(root, scripted, tmp_path / "out"))
    # A label that requires the G1 flag accepts it, and differs from b4 only in flags.
    old = dict(cmp.LABEL_FLAGS)
    cmp.LABEL_FLAGS["b5"] = ("reward.expected_detection",)
    try:
        for s in range(5):
            pth = root / "b5" / f"seed{s}" / "config.json"
            c = json.loads(pth.read_text())
            pth.write_text(json.dumps({**c, "flags": {**c.get("flags", {}), "reward.expected_detection": True}}))
        main(_compare_args(root, scripted, tmp_path / "out"))
        cfg = json.loads(cfg_path.read_text())
        cfg_path.write_text(json.dumps({**cfg, "gamma": 0.99}))
        with pytest.raises(SystemExit, match="gamma"):
            main(_compare_args(root, scripted, tmp_path / "out"))
    finally:
        cmp.LABEL_FLAGS.clear()
        cmp.LABEL_FLAGS.update(old)


def test_config_fields_added_later_default_for_older_runs(tmp_path):
    import json
    from eval.compare import main
    root, scripted = _fake_root(tmp_path)
    for s in range(5):                                  # b5 written by newer code: explicit default
        pth = root / "b5" / f"seed{s}" / "config.json"
        c = json.loads(pth.read_text())
        pth.write_text(json.dumps({**c, "credit_w_team": 1.0, "credit_w_individual": 1.0}))
    main(_compare_args(root, scripted, tmp_path / "out"))
    pth = root / "b5" / "seed2" / "config.json"
    c = json.loads(pth.read_text())
    pth.write_text(json.dumps({**c, "credit_w_team": 0.5}))
    with pytest.raises(SystemExit, match="credit_w_team"):
        main(_compare_args(root, scripted, tmp_path / "out"))


def test_parent_commit_admits_only_baseline_and_scripted_runs(tmp_path, monkeypatch):
    import json
    from eval.compare import main
    import eval.compare as cmp
    root, scripted = _fake_root(tmp_path)
    with pytest.raises(SystemExit, match="no recorded golden"):     # unknown parent commit
        main(_compare_args(root, scripted, tmp_path / "out") + ["--parent-commit", COMMIT])
    monkeypatch.setitem(cmp.GOLDEN_PARENTS, COMMIT, "fake golden for the test")
    new = "feedface" * 5
    # Every non-baseline run moves to a new commit; the baseline (b4) and scripted stay on COMMIT.
    for m in ("b5", "b6"):
        for d in (root / m).iterdir():
            (d / "manifest_train.json").write_text(json.dumps({"git_commit": new}))
            _rewrite_eval(root, m, int(d.name[4:]), {"provenance": {"git_commit": new}})
    with pytest.raises(SystemExit, match="different git commits"):
        main(_compare_args(root, scripted, tmp_path / "out"))      # opt-in is required
    main(_compare_args(root, scripted, tmp_path / "out") + ["--parent-commit", COMMIT])
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert sorted(summary["git_commits"]) == sorted([COMMIT, new])
    # The new-commit methods must still share one commit among themselves.
    (root / "b6" / "seed0" / "manifest_train_2.json").write_text(json.dumps({"git_commit": "ab" * 20}))
    with pytest.raises(SystemExit, match="different git commits"):
        main(_compare_args(root, scripted, tmp_path / "out") + ["--parent-commit", COMMIT])
    (root / "b6" / "seed0" / "manifest_train_2.json").unlink()
    # A baseline run from a third commit is refused even with the opt-in.
    (root / "b4" / "seed0" / "manifest_train_1.json").write_text(json.dumps({"git_commit": "cd" * 20}))
    with pytest.raises(SystemExit, match="parent runs"):
        main(_compare_args(root, scripted, tmp_path / "out") + ["--parent-commit", COMMIT])


def test_parent_commit_accepts_several_golden_commits(tmp_path, monkeypatch):
    """G2 vs G1: the parent runs (G1) and the scripted references may come from two different
    earlier commits, each with a golden fingerprint; a third commit is still refused."""
    import json
    import eval.compare as cmp
    from eval.compare import main
    root, scripted = _fake_root(tmp_path)
    older, new = "aa" * 20, "feedface" * 5
    monkeypatch.setitem(cmp.GOLDEN_PARENTS, COMMIT, "golden")
    monkeypatch.setitem(cmp.GOLDEN_PARENTS, older, "golden")
    for m in ("b5", "b6"):
        for d in (root / m).iterdir():
            (d / "manifest_train.json").write_text(json.dumps({"git_commit": new}))
            _rewrite_eval(root, m, int(d.name[4:]), {"provenance": {"git_commit": new}})
    rng = np.random.default_rng(0)
    _write_eval(scripted / "eval_validation_b1_sweep.npz",
                {"kind": "scripted", "policy": "b1_sweep", "actions": "deterministic",
                 "provenance": {"git_commit": older}}, np.full((5, 60), 20.0), rng)
    with pytest.raises(SystemExit, match="another commit"):
        main(_compare_args(root, scripted, tmp_path / "out") + ["--parent-commit", COMMIT])
    main(_compare_args(root, scripted, tmp_path / "out") + ["--parent-commit", COMMIT, older])
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert sorted(summary["git_commits"]) == sorted([COMMIT, older, new])
