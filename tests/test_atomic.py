"""Checkpoint and run-file writes are atomic: a failed write leaves the old file intact."""
import json

import pytest
import torch

from algos import atomic
from algos.mappo import Config, Trainer
from algos.train import check_or_write_config, config_dict, load_config, save_snapshot


def test_atomic_save_roundtrip_and_no_tmp_left(tmp_path):
    p = tmp_path / "a" / "x.pt"
    atomic.atomic_save({"w": torch.arange(4)}, p)
    assert torch.equal(torch.load(p)["w"], torch.arange(4))
    assert [q.name for q in p.parent.iterdir()] == ["x.pt"]


def test_failed_write_leaves_the_old_file_intact(tmp_path, monkeypatch):
    p = tmp_path / "x.pt"
    atomic.atomic_save({"w": torch.zeros(3)}, p)
    before = p.read_bytes()

    def broken(obj, f):          # writes half the data, then the "disconnect"
        f.write(b"partial garbage")
        raise OSError("disk went away")

    monkeypatch.setattr(torch, "save", broken)
    with pytest.raises(OSError):
        atomic.atomic_save({"w": torch.ones(3)}, p)
    assert p.read_bytes() == before and not (tmp_path / "x.pt.tmp").exists()
    # same for text files
    t = tmp_path / "done.json"
    atomic.atomic_write_text(t, "old")
    with pytest.raises(RuntimeError):
        atomic.atomic_write(t, lambda f: (f.write(b"new"), (_ for _ in ()).throw(RuntimeError("x"))))
    assert t.read_text() == "old"


def test_replace_failure_keeps_the_old_file(tmp_path, monkeypatch):
    p = tmp_path / "x.json"
    atomic.atomic_write_text(p, "old")
    monkeypatch.setattr(atomic.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("busy")))
    with pytest.raises(OSError):
        atomic.atomic_write_text(p, "new")
    assert p.read_text() == "old" and not (tmp_path / "x.json.tmp").exists()


def test_trainer_save_is_atomic(tmp_path, monkeypatch):
    t = Trainer(Config(missions=4, particles=64, device="cpu"))
    ckpt = tmp_path / "checkpoint.pt"
    t.save(ckpt)
    before = ckpt.read_bytes()
    t.steps = 12345
    monkeypatch.setattr(torch, "save", lambda obj, f: (f.write(b"x"), (_ for _ in ()).throw(OSError("die"))))
    with pytest.raises(OSError):
        t.save(ckpt)
    assert ckpt.read_bytes() == before
    monkeypatch.undo()
    t2 = Trainer(Config(missions=4, particles=64, device="cpu"))
    t2.load(ckpt)                                   # the old checkpoint still loads
    assert t2.steps == 0


def test_snapshot_and_config_writes_are_atomic(tmp_path, monkeypatch):
    t = Trainer(Config(missions=4, particles=64, device="cpu"))
    snap = tmp_path / "snapshots" / "u0010.pt"
    save_snapshot(t, snap)
    before = snap.read_bytes()
    monkeypatch.setattr(torch, "save", lambda obj, f: (f.write(b"x"), (_ for _ in ()).throw(OSError("die"))))
    with pytest.raises(OSError):
        save_snapshot(t, snap)
    assert snap.read_bytes() == before
    monkeypatch.undo()
    cfg = load_config("configs/b4_mappo.yaml", seed=0, device="cpu")
    out = tmp_path / "run"
    out.mkdir()
    check_or_write_config(out, cfg)
    assert json.loads((out / "config.json").read_text()) == config_dict(cfg)
    assert [p.name for p in out.iterdir()] == ["config.json"]
