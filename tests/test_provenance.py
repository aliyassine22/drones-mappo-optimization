"""Run provenance: hashes, manifests, config validation, resumable training."""
import json

import numpy as np
import pytest
import torch

from eval import provenance
from eval.provenance import config_hash, file_sha256, write_manifest


def test_file_sha256_known_value(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"abc")
    assert file_sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_config_hash_is_canonical():
    assert config_hash({"a": 1, "b": [1, 2]}) == config_hash({"b": [1, 2], "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})
    assert config_hash({"r": (1, 2)}) == config_hash({"r": [1, 2]})


def test_manifest_fields_and_never_overwrites(tmp_path):
    m = write_manifest(tmp_path, "train", {"seed": 3, "device": "cpu"})
    for key in ("timestamp_utc", "git_commit", "git_dirty", "git_diff_sha256", "env_version",
                "python", "numpy", "scipy", "torch", "gymnasium", "pettingzoo", "gpu_name",
                "argv", "platform", "seed", "device"):
        assert key in m
    assert m["env_version"] == "1.0" and m["seed"] == 3
    assert json.loads((tmp_path / "manifest_train.json").read_text()) == json.loads(json.dumps(m))
    write_manifest(tmp_path, "train", {})
    write_manifest(tmp_path, "train", {})
    assert (tmp_path / "manifest_train_1.json").exists() and (tmp_path / "manifest_train_2.json").exists()
    assert json.loads((tmp_path / "manifest_train.json").read_text())["seed"] == 3


def test_manifest_without_git_has_nulls(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "_git", lambda *a: None)
    m = write_manifest(tmp_path, "eval", {})
    assert m["git_commit"] is None and m["git_dirty"] is None and m["git_diff_sha256"] is None


# ---- config validation ------------------------------------------------------------------
def test_config_validation_rejects_bad_values():
    from algos.mappo import Config
    with pytest.raises(ValueError, match="unknown flags"):
        Config(flags={"reward.expected_detectoin": False})
    with pytest.raises(ValueError, match="method"):
        Config(method="mapp0")
    with pytest.raises(ValueError, match="difficulty"):
        Config(difficulty="easy")
    for method in ("mappo", "ippo", "shaping", "coma"):
        for difficulty in ("standard", "hard"):
            Config(method=method, difficulty=difficulty)


# ---- exact resume ------------------------------------------------------------------------
def _updates(t, n):
    for _ in range(n):
        t.progress = t.steps / t.cfg.budget
        r = t.collect()
        t.steps += int(r.mask.sum())
        t.targets(r)
        t.update(r)


@pytest.mark.parametrize("method", ["mappo", "coma"])
def test_resume_is_bit_identical_on_cpu(method, tmp_path):
    from algos.mappo import Config, Trainer
    cfg = Config(method=method, missions=6, budget=60_000, device="cpu", particles=64,
                 chunk=256, minibatches=2, epochs=2, seed=5)
    straight = Trainer(cfg)
    _updates(straight, 3)
    part = Trainer(cfg)
    _updates(part, 1)
    part.save(tmp_path / "c.pt")
    resumed = Trainer(cfg)
    resumed.load(tmp_path / "c.pt")
    _updates(resumed, 2)
    assert resumed.steps == straight.steps and resumed.updates == straight.updates == 3
    for a, b in zip(straight.actor.parameters(), resumed.actor.parameters()):
        assert torch.equal(a, b)
    for a, b in zip(straight.critic.parameters(), resumed.critic.parameters()):
        assert torch.equal(a, b)
    assert straight.norm.state() == resumed.norm.state()
    assert straight.rng.bit_generator.state == resumed.rng.bit_generator.state


# ---- train.py: config guard, log dedupe, snapshots, DONE ---------------------------------
def _cfg_file(tmp_path, **extra):
    import yaml
    p = tmp_path / "exp.yaml"
    p.write_text(yaml.safe_dump({"method": "mappo", "particles": 64, "epochs": 1, "chunk": 256,
                                 **extra}), encoding="utf-8")
    return str(p)


def _train(tmp_path, out, *flags, **extra):
    from algos import train
    train.main(["--config", _cfg_file(tmp_path, **extra), "--seed", "1", "--out", str(out),
                "--missions", "4", "--device", "cpu", *flags])


def test_train_resume_guard_log_dedupe_snapshots_and_done(tmp_path, capsys):
    out = tmp_path / "run"
    _train(tmp_path, out, "--budget", "2000", "--stop-after-updates", "3", "--checkpoint-every", "2",
           "--snapshot-every", "2")
    assert not (out / "final.pt").exists() and not (out / "done.json").exists()
    assert (out / "snapshots" / "u0002.pt").exists()
    snap = torch.load(out / "snapshots" / "u0002.pt", weights_only=False)
    assert "actor" in snap and "critic" not in snap and snap["updates"] == 2
    assert len((out / "log.jsonl").read_text().splitlines()) == 3
    saved_cfg = (out / "config.json").read_text()
    # a changed hyperparameter is refused and names the key; nothing is overwritten
    with pytest.raises(SystemExit, match="lr"):
        _train(tmp_path, out, "--budget", "2000", lr=0.5)
    assert (out / "config.json").read_text() == saved_cfg
    # a crash after the last checkpoint leaves rows that are redone on resume (simulated here)
    with (out / "log.jsonl").open("a") as f:
        f.write(json.dumps({"update": 4, "steps": 1, "t_rollout": 0, "t_update": 0}) + "\n")
    _train(tmp_path, out, "--budget", "2000")
    updates = [json.loads(ln)["update"] for ln in (out / "log.jsonl").read_text().splitlines()]
    assert updates == list(range(1, len(updates) + 1))
    done = json.loads((out / "done.json").read_text())
    assert done["updates"] == updates[-1] and done["steps"] >= 2000
    assert done["final_sha256"] == file_sha256(out / "final.pt")
    assert "DONE" in capsys.readouterr().out
    manifests = sorted(p.name for p in out.glob("manifest_train*.json"))
    assert manifests == ["manifest_train.json", "manifest_train_1.json"]
    second = json.loads((out / "manifest_train_1.json").read_text())
    assert second["resumed_from_update"] == 3 and second["seed"] == 1 and second["device"] == "cpu"
    assert second["config_hash"] == json.loads((out / "manifest_train.json").read_text())["config_hash"]


def test_resume_allows_a_device_difference():
    from algos.train import config_differences
    assert config_differences({"device": "cuda", "lr": 1}, {"device": "cpu", "lr": 1}) == []
    assert config_differences({"lr": 1}, {"lr": 2, "x": 3}) == ["lr", "x"]


def test_update_logs_separate_gradient_norms_and_clipped_fraction():
    import math
    from algos.mappo import Config, Trainer
    t = Trainer(Config(missions=4, budget=10_000, device="cpu", particles=64, chunk=256,
                       minibatches=2, epochs=1))
    t.progress = 0.0
    r = t.collect()
    t.steps += int(r.mask.sum())
    t.targets(r)
    d = t.update(r)
    for key in ("grad_actor", "grad_critic", "clipped_frac"):
        assert math.isfinite(d[key])
    assert d["grad_actor"] > 0 and d["grad_critic"] > 0 and 0.0 <= d["clipped_frac"] <= 1.0
