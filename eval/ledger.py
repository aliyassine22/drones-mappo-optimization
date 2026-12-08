"""Append-only evaluation ledger (results/eval_ledger.jsonl), guide 9.1.

Every evaluation writes a `start` line before it runs and a `done` line after. Test splits
(test_fast, test_bullet) are refused when the same key (checkpoint sha256, or policy and code
hash for scripted policies) already has any line for that split, unless the caller passes
`reuse_test=True`, which is recorded; they also require the full split. Keys come from
`method_key` (checkpoint or policy hash plus actions, task variant, team size and map). Validation and legacy
evaluations are recorded but never refused. Lines are never rewritten.
"""
from __future__ import annotations

import datetime
import json
import os
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "results" / "eval_ledger.jsonl"
TEST_SPLITS = ("test_fast", "test_bullet")
# Header fields copied into every ledger line.
KEEP = ("kind", "method", "policy", "seed", "run_dir", "checkpoint", "split", "id_first", "id_last",
        "missions", "limit", "full_split", "actions", "physics", "difficulty", "particles", "batch",
        "device", "drones", "size")


def method_key(base: str, header: dict) -> str:
    """Ledger key of one frozen method (guide 9.1, EXP-015): the checkpoint sha256 (or scripted
    policy hash) plus how it is deployed: action rule, task variant, team size and map. A test
    split is then used once per checkpoint/policy *and* deployment, so the sampled and mode rules
    of one checkpoint, or one checkpoint transferred to several team sizes and maps, are separate
    methods, while a repeat of the same one is refused."""
    return (f"{base}|{header.get('actions')}|{header.get('difficulty')}"
            f"|n{header.get('drones')}|s{header.get('size')}")


class LedgerRefusal(SystemExit):
    """Raised (as a command-line exit) when an evaluation breaks the test-split rules."""


def _path(path) -> Path:
    """Explicit path, else $DRONE_EVAL_LEDGER (the Colab queue keeps it on Drive), else the repo file."""
    if path is not None:
        return Path(path)
    env = os.environ.get("DRONE_EVAL_LEDGER")
    return Path(env) if env else LEDGER


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def entries(path=None) -> list:
    """All ledger lines, oldest first."""
    p = _path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(row: dict, path=None) -> None:
    p = _path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def check(header: dict, key: str, reuse_test: bool = False, path=None) -> int:
    """Raise LedgerRefusal if this evaluation is not allowed. Returns prior uses of key+split."""
    split = header["split"]
    prior = sum(1 for e in entries(path) if e.get("key") == key and e.get("split") == split
                and e.get("event") == "start")
    if split in TEST_SPLITS:
        if not header.get("full_split") or header.get("limit") is not None:
            raise LedgerRefusal(f"{split} must be evaluated on the full split (no --limit)")
        if prior and not reuse_test:
            raise LedgerRefusal(
                f"{split} was already evaluated {prior} time(s) for key {key[:16]}... "
                f"(see {_path(path)}); test splits are used once per frozen method. Pass "
                f"--i-know-this-reuses-test to override (the reuse is recorded)")
    return prior


def begin(header: dict, key: str, reuse_test: bool = False, path=None) -> dict:
    """Check the rules, then append the `start` line. Returns it (pass it to `finish`)."""
    prior = check(header, key, reuse_test, path)
    row = {"event": "start", "id": uuid.uuid4().hex, "timestamp_utc": _now(), "key": key,
           "checkpoint_sha256": header.get("checkpoint_sha256"),
           **{k: header[k] for k in KEEP if k in header},
           "prior_uses": prior, "reuse_test_flag": bool(reuse_test),
           "reuses_test": bool(header["split"] in TEST_SPLITS and prior > 0)}
    _append(row, path)
    return row


def finish(start: dict, extra: dict, path=None) -> dict:
    """Append the `done` line of an evaluation started with `begin`."""
    row = {"event": "done", "id": start["id"], "timestamp_utc": _now(), "key": start["key"],
           "split": start["split"], **extra}
    _append(row, path)
    return row
