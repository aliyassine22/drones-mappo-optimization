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
