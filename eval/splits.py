"""Fixed mission seed ranges (guide section 9.1). Ranges are half-open [low, high)."""
from __future__ import annotations

SPLITS = {
    "train": (10_000_000, 20_000_000),
    "validation": (20_000_000, 20_001_000),
    "test_fast": (30_000_000, 30_000_600),
    "test_bullet": (31_000_000, 31_000_300),
    "legacy": (2_520_000, 2_520_300),
}


def split_ids(name: str) -> range:
    """All mission seeds of an evaluation split (train is sampled, not enumerated)."""
    if name == "train":
        raise ValueError("training missions are sampled, use sample_train_ids")
    return range(*SPLITS[name])


def sample_train_ids(rng, size: int):
    """Sample training mission seeds (the only range training may use)."""
    return rng.integers(*SPLITS["train"], size=size)


def assert_train_ids(ids) -> None:
    """Raise if any mission seed lies outside the training range."""
    low, high = SPLITS["train"]
    bad = [int(i) for i in ids if not low <= int(i) < high]
    if bad:
        raise AssertionError(f"mission seeds outside the training range: {bad[:5]}")
