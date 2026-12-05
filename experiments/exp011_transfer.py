"""EXP-011 transfer table: the ID-free G1-T actor (trained with 3 drones) at other team sizes.

Usage: python -m experiments.exp011_transfer --root runs/exp011 --sizes 2 4 5 6 --seeds 0 1 2 3
       [--actions sampled] [--out results/exp011/transfer_sampled.md]

Reads <root>/n<k>/g1t_noid/seed<s>/eval_validation_<actions>.npz and
<root>/n<k>/scripted/eval_validation_<policy>.npz. For each team size it applies the
pre-registered H2 rule (experiments/EXP-011-id-free-actor-transfer.md, amended before any run
after Gate S0 QA attempt 1): the reference is the best of B1 Sweep, B2 Greedy and B2r Radio-aware
Greedy at that size (lowest mean capped time); the learned policy transfers iff the 95% interval
of the mission-level paired bootstrap of (seed-mean learned - reference) lies below 0 AND every
seed's mean capped time is below the reference's. It refuses evaluations whose team size,
missions, radios, split or actions differ from what is expected, a missing done.json, and
checkpoints that do not match it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.bootstrap import paired_difference
from eval.rl_eval import read_results

REFERENCES = ("b1_sweep", "b2_greedy", "b2_radio_greedy")
METHOD = "g1t_noid"
PREREGISTERED_SEEDS = [0, 1, 2, 3]


def load_size(root: Path, n: int, seeds, actions: str) -> tuple:
    """(learned arrays per seed, scripted arrays per policy) for team size n, checked."""
    learned, scripted, ref = {}, {}, None
    for s in seeds:
        d = root / f"n{n}" / METHOD / f"seed{s}"
        header, arrays = read_results(d / f"eval_validation_{actions}.npz")
        if not (d / "done.json").exists():
            raise SystemExit(f"{d}: done.json missing; cannot check the evaluated checkpoint")
        done = json.loads((d / "done.json").read_text(encoding="utf-8"))
        if done["final_sha256"] != header["checkpoint_sha256"]:
            raise SystemExit(f"{d}: evaluated checkpoint does not match done.json")
        learned[s] = (header, arrays)
    for p in REFERENCES:
        scripted[p] = read_results(root / f"n{n}" / "scripted" / f"eval_validation_{p}.npz")
    for name, (h, a) in [*((f"seed{s}", v) for s, v in learned.items()), *scripted.items()]:
        if h.get("drones", 3) != n:
            raise SystemExit(f"n{n}/{name}: evaluated with {h.get('drones', 3)} drones")
        if h["split"] != "validation" or not h["full_split"]:
            raise SystemExit(f"n{n}/{name}: not the full validation split")
        key = (tuple(a["ids"]), tuple(a["radios"]))
        if ref is None:
            ref = key
        elif key != ref:
            raise SystemExit(f"n{n}/{name}: other missions or radios")
    for s, (h, _) in learned.items():
        if h["actions"] != actions or h.get("seed") != s:
            raise SystemExit(f"n{n}/seed{s}: actions {h['actions']} / seed {h.get('seed')}")
    return learned, scripted


def summarise(root: Path, sizes, seeds, actions: str, resamples: int = 10_000) -> dict:
    out = {}
    for n in sizes:
        learned, scripted = load_size(root, n, seeds, actions)
        per_seed = np.stack([np.asarray(learned[s][1]["capped_s"], float) for s in seeds])
        det = np.stack([np.asarray(learned[s][1]["found"], float) for s in seeds])
        row = {"learned": {"capped_s": float(per_seed.mean()),
                           "capped_s_seed_sd": float(per_seed.mean(axis=(1, 2)).std(ddof=1)),
                           "detection": float(det.mean()),
                           "per_seed": per_seed.mean(axis=(1, 2)).tolist()},
               "references": {}}
        mean = per_seed.mean(0)
        for p, (_, a) in scripted.items():
            ref = np.asarray(a["capped_s"], float)
            i = paired_difference(mean, ref, resamples, 0)
            row["references"][p] = {"capped_s": float(ref.mean()),
                                    "detection": float(np.asarray(a["found"], float).mean()),
                                    "diff": i.mean, "low": i.low, "high": i.high,
                                    "seeds_better": int(sum(per_seed[k].mean() < ref.mean()
                                                            for k in range(len(seeds))))}
        best = min(REFERENCES, key=lambda p: row["references"][p]["capped_s"])
        r = row["references"][best]
        row["best_reference"] = best
        row["transfers"] = bool(r["high"] < 0 and r["seeds_better"] == len(seeds))
        out[n] = row
    return out


def table(s: dict, actions: str, seeds) -> str:
    lines = [f"# EXP-011 transfer: {METHOD} trained with 3 drones ({actions} actions, seeds "
             f"{', '.join(map(str, seeds))}; validation 1000 missions x 5 radios)", "",
             "| drones | learned capped s (seed SD) | detection | Sweep | Greedy | Radio-aware Greedy | "
             "best reference | learned - best [95%] | seeds better | transfers (H2) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for n, row in s.items():
        L, R = row["learned"], row["references"]
        b = R[row["best_reference"]]
        lines.append(f"| {n} | {L['capped_s']:.2f} ({L['capped_s_seed_sd']:.2f}) | {L['detection']:.3f} | "
                     f"{R['b1_sweep']['capped_s']:.2f} | {R['b2_greedy']['capped_s']:.2f} | "
                     f"{R['b2_radio_greedy']['capped_s']:.2f} | {row['best_reference']} | "
                     f"{b['diff']:+.2f} [{b['low']:+.2f}, {b['high']:+.2f}] | "
                     f"{b['seeds_better']}/{len(L['per_seed'])} | {'yes' if row['transfers'] else 'no'} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--sizes", nargs="+", type=int, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--actions", default="sampled", choices=["sampled", "mode"])
    ap.add_argument("--out")
    ap.add_argument("--exploratory", action="store_true",
                    help="allow seeds other than the pre-registered 0-3 (output marked exploratory)")
    args = ap.parse_args(argv)
    if sorted(args.seeds) != PREREGISTERED_SEEDS and not args.exploratory:
        raise SystemExit(f"EXP-011 pre-registers seeds {PREREGISTERED_SEEDS}; got {args.seeds} "
                         "(use --exploratory for anything else)")
    s = summarise(Path(args.root), args.sizes, args.seeds, args.actions)
    text = table(s, args.actions, args.seeds)
    if args.exploratory:
        text = "**EXPLORATORY: not the pre-registered seed set.**" + "

" + text
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(s, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
