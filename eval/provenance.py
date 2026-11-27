"""Run provenance: manifests (commit, versions, device, command line) and hashes.

Every train or eval run writes `manifest_<kind>.json` next to its outputs, so a number can be
traced to the code, the environment version and the packages that produced it.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path) -> str:
    """Hex SHA-256 of a file, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def config_hash(cfg_dict: dict) -> str:
    """SHA-256 of the canonical JSON (sorted keys, no spaces) of a config dict."""
    text = json.dumps(cfg_dict, sort_keys=True, separators=(",", ":"), default=list)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git(*args) -> bytes | None:
    try:
        res = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout if res.returncode == 0 else None


def git_state() -> dict:
    """Commit, dirty flag and hash of `git diff HEAD`; all null when not a git repository."""
    head = _git("rev-parse", "HEAD")
    if head is None:
        return {"git_commit": None, "git_dirty": None, "git_diff_sha256": None}
    diff = _git("diff", "HEAD") or b""
    status = _git("status", "--porcelain", "--untracked-files=no") or b""
    return {"git_commit": head.decode().strip(), "git_dirty": bool(status.strip()),
            "git_diff_sha256": hashlib.sha256(diff).hexdigest()}


def _version(name: str) -> str | None:
    try:
        return __import__(name).__version__
    except Exception:  # package missing or without __version__
        return None


def _torch_info() -> dict:
    try:
        import torch
    except ImportError:
        return {"torch_cuda_available": None, "gpu_name": None}
    cuda = bool(torch.cuda.is_available())
    return {"torch_cuda_available": cuda, "gpu_name": torch.cuda.get_device_name(0) if cuda else None}


def write_manifest(out_dir: Path, kind: str, extra: dict) -> dict:
    """Write `manifest_<kind>.json` (never overwriting: `_1`, `_2`, ... if it exists).

    `extra` is merged in last. Pass `device` in `extra` for the device actually used.
    """
    from sim.constants import ENV_VERSION
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "kind": kind,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        **git_state(),
        "env_version": ENV_VERSION,
        "python": platform.python_version(),
        "numpy": _version("numpy"), "scipy": _version("scipy"), "torch": _version("torch"),
        "gymnasium": _version("gymnasium"), "pettingzoo": _version("pettingzoo"),
        **_torch_info(),
        "argv": list(sys.argv),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        **extra,
    }
    path = out_dir / f"manifest_{kind}.json"
    n = 0
    while path.exists():
        n += 1
        path = out_dir / f"manifest_{kind}_{n}.json"
    path.write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    return manifest
