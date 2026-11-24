"""Evaluate a trained actor on a seed split under all five radio conditions.

Usage: python -m eval.rl_eval RUN_DIR [--split validation] [--limit N] [--sample]
Never run this on the test splits except for a frozen method (guide 9.1).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from algos.critics import Actor
from algos.mappo import ActorPolicy
from eval.run_matrix import run_crossed
from eval.splits import split_ids


def summarize(results: dict) -> dict:
    """Per-radio and overall means of the metrics of guide 9.3."""
    out = {}
    for radio, o in results.items():
        out[radio] = {"detection": float(o.found.mean()), "crash": float(o.crashed.mean()),
                      "capped_s": float(o.capped_seconds.mean()),
                      "duplicate_scans": float(o.duplicate_scans.sum() / max(1, o.searches.sum())),
                      "coverage": float(o.coverage.mean()), "sent": float(o.sent.mean())}
    out["all"] = {k: float(np.mean([out[r][k] for r in results])) for k in out["off"]}
    return out


def load_actor(checkpoint, device="cpu") -> Actor:
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    actor = Actor().to(device)
    actor.load_state_dict(state["actor"])
    return actor.eval()


def evaluate(checkpoint, ids, greedy: bool = True, device="cpu", physics="fast",
             difficulty="standard", batch: int = 100) -> dict:
    """Crossed evaluation of a checkpoint. Returns {radio: Outcome}."""
    actor = load_actor(checkpoint, device)
    return run_crossed(ids, lambda n: ActorPolicy(actor, n, device=device, greedy=greedy),
                       physics=physics, difficulty=difficulty, batch=batch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sample", action="store_true", help="sample actions instead of the mode")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    ids = np.array(split_ids(args.split))[:args.limit]
    checkpoint = run / "final.pt" if (run / "final.pt").exists() else run / "checkpoint.pt"
    results = evaluate(checkpoint, ids, greedy=not args.sample, device=args.device,
                       difficulty=cfg.get("difficulty", "standard"))
    summary = summarize(results)
    for radio, row in summary.items():
        print(f"{radio:10s} " + "  ".join(f"{k} {v:.3f}" for k, v in row.items()))
    (run / f"eval_{args.split}{'_sample' if args.sample else ''}.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
