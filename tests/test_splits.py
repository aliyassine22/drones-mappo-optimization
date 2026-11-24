"""Seed hygiene (guide rule 6 and section 9.1)."""
import itertools

import numpy as np
import pytest

from eval.splits import SPLITS, assert_train_ids, sample_train_ids, split_ids


def test_ranges_never_overlap():
    for a, b in itertools.combinations(SPLITS.values(), 2):
        assert a[1] <= b[0] or b[1] <= a[0]


def test_split_sizes_follow_the_guide():
    sizes = {k: len(split_ids(k)) for k in SPLITS if k != "train"}
    assert sizes == {"validation": 1000, "test_fast": 600, "test_bullet": 300, "legacy": 300}
    assert SPLITS["train"][1] - SPLITS["train"][0] == 10_000_000


def test_sampled_training_seeds_pass_and_others_fail():
    ids = sample_train_ids(np.random.default_rng(0), 1000)
    assert_train_ids(ids)
    for split in ("validation", "test_fast", "test_bullet", "legacy"):
        with pytest.raises(AssertionError):
            assert_train_ids([split_ids(split)[0]])


def test_train_split_cannot_be_enumerated():
    with pytest.raises(ValueError):
        split_ids("train")
