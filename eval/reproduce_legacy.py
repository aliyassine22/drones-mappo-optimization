"""Reproduce the old literature holdout on PyBullet (guide 4.3 and 7.3).

Usage: python -m eval.reproduce_legacy POLICY OUT_DIR
Writes per-mission rows and compares them with docs/reproduction_targets.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from baselines import cem_policies as cem
from eval.run_matrix import run_legacy
from eval.splits import split_ids

TARGETS = {"lookahead": "lookahead_search", "miss_likelihood": "belief_update",
           "transit": "transit_variant", "fixed_scan": "fixed"}
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    name, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    ids = np.array(split_ids("legacy"))
    result = run_legacy(ids, getattr(cem, name))
    rows = np.column_stack([ids, result.found, result.crashed, result.time, result.returns])
    np.savetxt(out / f"{name}.csv", rows, delimiter=",",
               header="seed,found,crash,capped_steps,return", comments="")
    target = np.loadtxt(ROOT / "docs" / "reproduction_targets" / f"literature-{TARGETS[name]}.csv",
                        delimiter=",", skiprows=1)
    same = (rows[:, :4] == target[:, :4]).all(1)
    print(f"{name}: found {int(result.found.sum())}/300 (target {int(target[:, 1].sum())}), "
          f"mean capped {result.capped_seconds.mean():.3f} s (target {target[:, 3].mean() * .5:.3f}), "
          f"crashes {int(result.crashed.sum())}, rows equal to target {int(same.sum())}/300")


if __name__ == "__main__":
    main()
