"""Atomic file writes: write <name>.tmp, flush to disk, then os.replace onto the target.

A crash or a Colab disconnect during the write leaves the previous file intact (or no file), never
a truncated one.
"""
from __future__ import annotations

import os
from pathlib import Path


def _tmp(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def atomic_write(path, write) -> None:
    """Call write(file_object) on <path>.tmp (binary), then replace `path` with it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    try:
        with tmp.open("wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_save(obj, path) -> None:
    """torch.save(obj, path) atomically."""
    import torch
    atomic_write(path, lambda f: torch.save(obj, f))


def atomic_write_text(path, text: str, encoding: str = "utf-8") -> None:
    atomic_write(path, lambda f: f.write(text.encode(encoding)))
