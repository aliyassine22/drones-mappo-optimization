"""EXP-007 gate (pre-registered): does silencing the radio hurt in the private-report variant?

Usage: python -m experiments.exp007_gate --scripted DIR [--split validation] [--allow-partial]
Reads DIR/eval_<split>_<policy>.npz written by `eval.scripted_eval --difficulty private`.
For each policy: delta = mean over missions of capped time (off - reliable), with a mission-level
paired bootstrap 95% interval (10,000 resamples, seed 0). Best B3 = lowest mean capped time under
`reliable`. Communication matters iff, for the best B3, delta > 1.0 s and the interval is above 0.
Refuses evaluations that are not on the private variant or not the full split, unless
--allow-partial (smoke runs only; never a result).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from eval.bootstrap import paired_difference
from eval.rl_eval import read_results

GATE_POLICIES = ("b2_radio_greedy", "b3_transit", "b3_lookahead", "b3_miss_likelihood")
CONTEXT = ("b1_sweep", "b2_greedy")
B3 = ("b3_transit", "b3_lookahead", "b3_miss_likelihood")
THRESHOLD_S = 1.0


def load(root: Path, split: str, policy: str, allow_partial: bool):
    header, arrays = read_results(root / f"eval_{split}_{policy}.npz")
    if header["difficulty"] != "private":
        raise SystemExit(f"{policy}: difficulty {header['difficulty']!r}, expected 'private'")
    if not header["full_split"] and not allow_partial:
        raise SystemExit(f"{policy}: not the full split (use --allow-partial for a smoke only)")
    radios = list(arrays["radios"])
    return header, {r: arrays["capped_s"][radios.index(r)] for r in radios}, arrays


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scripted", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--resamples", type=int, default=10_000)
    a = ap.parse_args(argv)
    root = Path(a.scripted)
    rows, ids = {}, None
    for policy in GATE_POLICIES + CONTEXT:
        path = root / f"eval_{a.split}_{policy}.npz"
        if policy in CONTEXT and not path.exists():
            continue
        header, capped, arrays = load(root, a.split, policy, a.allow_partial)
        if ids is None:
            ids = arrays["ids"]
        elif not np.array_equal(ids, arrays["ids"]):
            raise SystemExit(f"{policy}: evaluated on different missions")
        diff = paired_difference(capped["off"][None], capped["reliable"][None],
                                 resamples=a.resamples, seed=0)
        rows[policy] = {"missions": int(header["missions"]), "full_split": header["full_split"],
                        **{f"{r}_s": float(v.mean()) for r, v in capped.items()},
                        "off_minus_reliable": diff}
    best = min(B3, key=lambda p: rows[p]["reliable_s"])
    d = rows[best]["off_minus_reliable"]
    matters = d.mean > THRESHOLD_S and d.low > 0
    partial = not all(r["full_split"] for r in rows.values())
    print(f"EXP-007 gate{' (PARTIAL: smoke only, not a result)' if partial else ''}; "
          f"{len(ids)} missions, split {a.split}")
    print(f"{'policy':20s} {'reliable':>9s} {'off':>9s}  off - reliable [95% CI]")
    for p, r in rows.items():
        i = r["off_minus_reliable"]
        print(f"{p:20s} {r['reliable_s']:9.3f} {r['off_s']:9.3f}  {i.mean:+.3f} "
              f"[{i.low:+.3f}, {i.high:+.3f}]")
    print(f"best B3 (lowest reliable): {best}; delta {d.mean:+.3f} s [{d.low:+.3f}, {d.high:+.3f}]")
    print(f"communication matters (delta > {THRESHOLD_S} s and CI above 0): {matters}")
    return {"rows": rows, "best_b3": best, "matters": matters, "partial": partial}


if __name__ == "__main__":
    main()
