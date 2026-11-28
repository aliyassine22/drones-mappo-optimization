"""Learning-curve summary from training logs (log.jsonl), for the experiment record.

Usage: python -m experiments.learning_curves --root runs/exp001 --methods b4 b5 b6 b7 --seeds 0 1 2 3 --out results/exp001/learning_curves.md
Training-rollout statistics only (training missions, sampled actions, training radios); not evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read(path: Path) -> list:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def summarise(rows: list, window: int = 10, tail: int = 50) -> dict:
    u = np.array([r["update"] for r in rows], float)
    t = np.array([r["time_s"] for r in rows], float)
    f = np.array([r["found"] for r in rows], float)
    k = np.ones(window) / window
    ts = np.convolve(t, k, mode="valid")          # moving average, aligned to the window end
    us = u[window - 1:]
    at = {q: float(ts[np.searchsorted(us, q)]) for q in (25, 50, 100) if q <= us[-1]}
    at["end"] = float(ts[-1])
    last = u >= u[-1] - tail + 1
    slope = float(np.polyfit(u[last], t[last], 1)[0]) * 100   # seconds per 100 updates
    return {"updates": int(u[-1]), "time_at": at, "found_end": float(np.mean(f[-window:])),
            "slope_last50_s_per_100u": slope, "drop_after_50": at.get(50, np.nan) - at["end"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    lines = ["# Learning curves (training rollouts, not evaluation)", "",
             "Training capped time (s) = moving average over 10 updates of the per-update training-rollout mean. "
             "Slope = least-squares slope of the raw per-update value over the last 50 updates. "
             "Negative slope = still improving.", "",
             "| run | updates | time @25 | time @50 | time @100 | time end | drop after u50 | slope last 50 (s / 100 updates) | found end |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m in a.methods:
        for s in a.seeds:
            r = summarise(read(Path(a.root) / m / f"seed{s}" / "log.jsonl"))
            ta = r["time_at"]
            lines.append(f"| {m}/seed{s} | {r['updates']} | {ta.get(25, float('nan')):.2f} | {ta.get(50, float('nan')):.2f} | "
                         f"{ta.get(100, float('nan')):.2f} | {ta['end']:.2f} | {r['drop_after_50']:.2f} | "
                         f"{r['slope_last50_s_per_100u']:+.2f} | {r['found_end']:.3f} |")
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
