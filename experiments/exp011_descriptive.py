"""EXP-011 descriptive table (not part of the decision rules): g1t_noid by team size.

Usage: python -m experiments.exp011_descriptive --root runs/exp011 --out results/exp011/descriptive_by_team_size.md

Team size 3 reads <root>/g1t_noid/seed<s>; other sizes read <root>/n<k>/g1t_noid/seed<s>. Reports
capped time, detection, duplicate rate (duplicate scans / searches per radio, eval.compare's
definition) and capped time per radio condition, sampled actions, seeds 0-3.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from eval.rl_eval import read_results


def table(root: Path, sizes=(2, 3, 4, 5, 6), seeds=(0, 1, 2, 3), actions="sampled") -> str:
    lines, radios = [], None
    for n in sizes:
        base = root / "g1t_noid" if n == 3 else root / f"n{n}" / "g1t_noid"
        runs = [read_results(base / f"seed{s}" / f"eval_validation_{actions}.npz") for s in seeds]
        for h, _ in runs:
            if h.get("drones", 3) != n or not h["full_split"] or h["split"] != "validation":
                raise SystemExit(f"{base}: not a full validation evaluation with {n} drones")
        radios = radios or [str(r) for r in runs[0][1]["radios"]]
        cap = np.stack([np.asarray(a["capped_s"], float) for _, a in runs])
        dup = np.mean([(np.asarray(a["duplicate_scans"], float).sum(1)
                        / np.maximum(1, np.asarray(a["searches"], float).sum(1))).mean() for _, a in runs])
        det = np.mean([np.asarray(a["found"], float).mean() for _, a in runs])
        lines.append(f"| {n} | {cap.mean():.2f} | {det:.3f} | {dup:.3f} | "
                     + " | ".join(f"{x:.2f}" for x in cap.mean(axis=(0, 2))) + " |")
    head = [f"# EXP-011 descriptive (not part of the decision rules): g1t_noid by team size, "
            f"{actions} actions, seeds {', '.join(map(str, seeds))}, validation", "",
            "Duplicate rate = duplicate scans / searches per radio, averaged over radios and seeds "
            "(eval.compare's definition). Per-radio columns: capped time (s).", "",
            "| drones | capped s | detection | duplicate rate | " + " | ".join(radios) + " |",
            "|---|---|---|---|" + "---|" * len(radios)]
    return "\n".join(head + lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--actions", default="sampled", choices=["sampled", "mode"])
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    text = table(Path(args.root), actions=args.actions)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
