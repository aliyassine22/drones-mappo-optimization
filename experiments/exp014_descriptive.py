"""EXP-014 descriptive tables (not part of the decision rules): per method and rung, capped time,
detection, duplicate rate (duplicate scans / searches per radio, eval.compare's definition; Sweep at
the rung as reference) and capped time per radio; plus B4 training curves (last logged update).

Usage: python -m experiments.exp014_descriptive --root runs/exp012 [--actions sampled]
       [--out results/exp014/descriptive_sampled.md]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.rl_eval import read_results
from experiments.exp012_transfer import rung_dir

RUNGS = [(4, 48), (5, 54), (6, 60)]
SEEDS = (0, 1, 2, 3)


def _row(name, results):
    cap = np.stack([np.asarray(a["capped_s"], float) for a in results])
    dup = np.mean([(np.asarray(a["duplicate_scans"], float).sum(1)
                    / np.maximum(1, np.asarray(a["searches"], float).sum(1))).mean() for a in results])
    det = np.mean([np.asarray(a["found"], float).mean() for a in results])
    return (f"| {name} | {cap.mean():.2f} | {det:.3f} | {dup:.3f} | "
            + " | ".join(f"{x:.2f}" for x in cap.mean(axis=(0, 2))) + " |")


def table(root: Path, actions: str = "sampled") -> str:
    lines, radios = [], None
    for n, size in RUNGS:
        base = root / rung_dir(n, size)
        groups = {
            "F (g1t_sf_ft)": [base / "g1t_sf_ft" / f"seed{s}" / f"eval_validation_{actions}.npz" for s in SEEDS],
            "B4 (b4_sf)": [base / "b4_sf" / f"seed{s}" / f"eval_validation_{actions}.npz" for s in SEEDS],
            "CEM (b3_lookahead_rt)": [base / "scripted" / "eval_validation_b3_lookahead_rt.npz"],
            "Sweep (b1_sweep)": [base / "scripted" / "eval_validation_b1_sweep.npz"],
        }
        for name, files in groups.items():
            res = []
            for f in files:
                h, a = read_results(f)
                if (h.get("drones"), h.get("size")) != (n, size) or not h["full_split"] \
                        or h["split"] != "validation":
                    raise SystemExit(f"{f}: not a full validation evaluation at {n} / {size} m")
                radios = radios or [str(r) for r in a["radios"]]
                res.append(a)
            lines.append(_row(f"{n}/{size} m {name}", res))
    head = [f"# EXP-014 descriptive (not part of the decision rules), {actions} actions for the "
            "learned policies, validation", "",
            "Duplicate rate = duplicate scans / searches per radio, averaged over radios and seeds. "
            "Per-radio columns: capped time (s).", "",
            "| rung / method | capped s | detection | duplicate rate | " + " | ".join(radios) + " |",
            "|---|---|---|---|" + "---|" * len(radios)]
    curves = ["", "## B4 training (last logged update per seed; training rollouts)", "",
              "| rung | seed | updates | steps | found | time s | KL | clip frac | entropy |",
              "|---|---|---|---|---|---|---|---|---|"]
    for n, size in RUNGS:
        for s in SEEDS:
            log = root / rung_dir(n, size) / "b4_sf" / f"seed{s}" / "log.jsonl"
            last = json.loads(log.read_text(encoding="utf-8").strip().splitlines()[-1])
            curves.append(f"| {n}/{size} | {s} | {last['update']} | {last['steps']} | "
                          f"{last['found']:.3f} | {last['time_s']:.1f} | {last['kl']:.4f} | "
                          f"{last['clipfrac']:.3f} | {last['entropy']:.3f} |")
    return "\n".join(head + lines + curves) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--actions", default="sampled", choices=["sampled", "mode"])
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    text = table(Path(args.root), args.actions)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
