"""Exploratory (EXP-002): G1 (seed-averaged) vs each CEM planner, mission-level bootstrap on capped time.

Usage: python -m experiments.g1_vs_cem --root runs/exp002 > results/exp002/g1_vs_cem.txt
Ignores seed variance (small for G1). Not a pre-registered comparison.
"""
import argparse

import numpy as np

from eval.rl_eval import read_results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    a = ap.parse_args(argv)
    g = np.mean([read_results(f"{a.root}/g1/seed{s}/eval_validation_sampled.npz")[1]["capped_s"]
                 for s in a.seeds], 0)
    rng = np.random.default_rng(0)
    for p in ("b3_transit", "b3_lookahead", "b3_miss_likelihood"):
        c = read_results(f"{a.root}/scripted/eval_validation_{p}.npz")[1]["capped_s"]
        d = (g - c).mean(0)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"{p}: G1 - CEM = {d.mean():.3f} s [{lo:.3f}, {hi:.3f}] (missions {len(d)})")


if __name__ == "__main__":
    main()
