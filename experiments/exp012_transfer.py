"""EXP-012 transfer table: zero-shot (Z, label g1t_sf) and fine-tuned (F, label g1t_sf_ft) at each
rung, against the best scripted reference at that rung.

Usage: python -m experiments.exp012_transfer --root runs/exp012 --rungs 4@48 5@54 6@60
       [--actions sampled] [--seeds 0 1 2 3] [--split validation]
       [--out results/exp012/transfer_sampled.md]

Reads <root>/n<k>_s<L>/<arm>/seed<s>/eval_<split>_<actions>.npz (+ done.json) and
<root>/n<k>_s<L>/scripted/eval_<split>_<policy>.npz (split: validation, or test_fast for the
EXP-015 confirmation). Rule (experiments/EXP-012-scaled-
transfer.md, pre-registered): metric = capped time to first detection in seconds, misses scored
at the rung's time limit (H x 0.5 s); reference R = the one of B1 Sweep, B2 Greedy, B2r
Radio-aware Greedy with the lowest mean capped time over the full split at that rung; Delta =
seed-mean learned - R, mission-level paired bootstrap (10,000 resamples, seed 0, missions x
radios as in EXP-011); an arm **transfers** at a rung iff the 95% interval lies below 0 AND each
of the 4 seeds' mean capped time is below R's mean. Refuses evaluations at another team size or
map, other missions or radios, a partial split, a missing done.json or a checkpoint that does not
match it, and a fine-tune whose init_sha256 is not its source seed's final.pt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.bootstrap import paired_difference
from eval.rl_eval import read_results

from eval.compare import SIZE_FREE_FLAGS

REFERENCES = ("b1_sweep", "b2_greedy", "b2_radio_greedy")
FT_BUDGET, FT_FREEZE = 300_000, 5
ARMS = {"Z": "g1t_sf", "F": "g1t_sf_ft"}
PREREGISTERED_SEEDS = [0, 1, 2, 3]
SPLITS = ("validation", "test_fast")


def rung_dir(n: int, size: int) -> str:
    return f"n{n}" if size == 42 else f"n{n}_s{size}"


def parse_rung(text: str) -> tuple:
    n, _, size = text.partition("@")
    return int(n), int(size or 42)


def _check(name, header, arrays, n, size, ref, split="validation"):
    if (header.get("drones", 3), header.get("size", 42)) != (n, size):
        raise SystemExit(f"{name}: evaluated at {header.get('drones', 3)} drones / "
                         f"{header.get('size', 42)} m, expected {n} / {size}")
    if header["split"] != split or not header["full_split"]:
        raise SystemExit(f"{name}: not the full {split} split")
    from eval.splits import SPLITS as RANGES
    low, high = RANGES[split]
    ids = np.asarray(arrays["ids"])
    if len(ids) == 0 or ids.min() < low or ids.max() >= high:
        raise SystemExit(f"{name}: mission ids outside the {split} range [{low}, {high})")
    key = (tuple(arrays["ids"]), tuple(arrays["radios"]))
    if ref is not None and key != ref:
        raise SystemExit(f"{name}: other missions or radios")
    return key


def load_rung(root: Path, n: int, size: int, seeds, actions: str, split: str = "validation") -> tuple:
    """({arm: {seed: arrays}}, {policy: arrays}) for one rung, checked."""
    base, ref, learned, scripted = root / rung_dir(n, size), None, {}, {}
    for arm, label in ARMS.items():
        learned[arm] = {}
        for s in seeds:
            d = base / label / f"seed{s}"
            header, arrays = read_results(d / f"eval_{split}_{actions}.npz")
            if not (d / "done.json").exists():
                raise SystemExit(f"{d}: done.json missing; cannot check the evaluated checkpoint")
            done = json.loads((d / "done.json").read_text(encoding="utf-8"))
            if done["final_sha256"] != header["checkpoint_sha256"]:
                raise SystemExit(f"{d}: evaluated checkpoint does not match done.json")
            if header["actions"] != actions or header.get("seed") != s:
                raise SystemExit(f"{d}: actions {header['actions']} / seed {header.get('seed')}")
            if arm == "Z":
                # the zero-shot copy is the source run's final.pt (Gate S2 QA attempt 3, note 2)
                src = root / ARMS["Z"] / f"seed{s}" / "done.json"
                if not src.exists():
                    raise SystemExit(f"{src} missing: cannot check the zero-shot copy {d}")
                if json.loads(src.read_text(encoding="utf-8"))["final_sha256"] != done["final_sha256"]:
                    raise SystemExit(f"{d}: not the source run's final.pt ({src})")
            if arm == "F":
                cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
                # the pre-registered fine-tune configuration (Gate S2 QA attempt 3, note 3)
                expect = {"budget": FT_BUDGET, "actor_freeze_updates": FT_FREEZE,
                          "drones": n, "size": size}
                wrong = {k: cfg.get(k) for k, v in expect.items() if cfg.get(k) != v}
                on = sorted(k for k, v in (cfg.get("flags") or {}).items() if v)
                if wrong or on != sorted(SIZE_FREE_FLAGS):
                    raise SystemExit(f"{d}: fine-tune config differs from the pre-registration: "
                                     f"{wrong or ''} flags {on}")
                # fine-tune seed k must start from source seed k (Gate S2 QA attempt 2, blocker 1)
                init = cfg.get("init_sha256")
                src = base / ARMS["Z"] / f"seed{s}" / "done.json"
                want = json.loads(src.read_text(encoding="utf-8"))["final_sha256"]
                if init != want:
                    raise SystemExit(f"{d}: init_sha256 {str(init)[:12]} is not the source seed "
                                     f"{s}'s final.pt ({want[:12]})")
            ref = _check(str(d), header, arrays, n, size, ref, split)
            learned[arm][s] = arrays
    for p in REFERENCES:
        header, arrays = read_results(base / "scripted" / f"eval_{split}_{p}.npz")
        ref = _check(f"{base}/scripted/{p}", header, arrays, n, size, ref, split)
        scripted[p] = arrays
    return learned, scripted


def summarise(root: Path, rungs, seeds, actions: str, resamples: int = 10_000,
              split: str = "validation") -> dict:
    out = {}
    for n, size in rungs:
        learned, scripted = load_rung(root, n, size, seeds, actions, split)
        refs = {p: float(np.asarray(a["capped_s"], float).mean()) for p, a in scripted.items()}
        best = min(REFERENCES, key=lambda p: refs[p])
        ref = np.asarray(scripted[best]["capped_s"], float)
        row = {"references": {p: {"capped_s": v, "detection": float(
                   np.asarray(scripted[p]["found"], float).mean())} for p, v in refs.items()},
               "best_reference": best, "arms": {}}
        for arm, per in learned.items():
            cap = np.stack([np.asarray(per[s]["capped_s"], float) for s in seeds])
            det = np.stack([np.asarray(per[s]["found"], float) for s in seeds])
            i = paired_difference(cap.mean(0), ref, resamples, 0)
            seed_means = cap.mean(axis=(1, 2))
            better = int(sum(m < ref.mean() for m in seed_means))
            row["arms"][arm] = {"label": ARMS[arm], "capped_s": float(cap.mean()),
                                "capped_s_seed_sd": float(seed_means.std(ddof=1)),
                                "detection": float(det.mean()), "per_seed": seed_means.tolist(),
                                "diff": i.mean, "low": i.low, "high": i.high,
                                "seeds_better": better,
                                "transfers": bool(i.high < 0 and better == len(seeds))}
        out[f"{n}@{size}"] = row
    return out


def split_label(split: str) -> str:
    return {"validation": "validation 1000", "test_fast": "test_fast 600"}[split] + " missions x 5 radios"


def table(s: dict, actions: str, seeds, split: str = "validation") -> str:
    lines = [f"# EXP-012 transfer vs best scripted reference ({actions} actions, seeds "
             f"{', '.join(map(str, seeds))}; {split_label(split)})", "",
             "| rung (drones @ map) | Sweep | Greedy | Radio-aware Greedy | best | arm | learned capped s "
             "(seed SD) | detection | learned - best [95%] | seeds better | transfers |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for rung, row in s.items():
        R = row["references"]
        for arm, a in row["arms"].items():
            lines.append(f"| {rung} m | {R['b1_sweep']['capped_s']:.2f} | {R['b2_greedy']['capped_s']:.2f} | "
                         f"{R['b2_radio_greedy']['capped_s']:.2f} | {row['best_reference']} | "
                         f"{arm} ({a['label']}) | {a['capped_s']:.2f} ({a['capped_s_seed_sd']:.2f}) | "
                         f"{a['detection']:.3f} | {a['diff']:+.2f} [{a['low']:+.2f}, {a['high']:+.2f}] | "
                         f"{a['seeds_better']}/{len(a['per_seed'])} | {'yes' if a['transfers'] else 'no'} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--rungs", nargs="+", required=True, help="e.g. 4@48 5@54 6@60")
    ap.add_argument("--seeds", nargs="+", type=int, default=PREREGISTERED_SEEDS)
    ap.add_argument("--actions", default="sampled", choices=["sampled", "mode"])
    ap.add_argument("--split", default="validation", choices=SPLITS)
    ap.add_argument("--out")
    ap.add_argument("--exploratory", action="store_true",
                    help="allow seeds other than the pre-registered 0-3 (output marked exploratory)")
    args = ap.parse_args(argv)
    if sorted(args.seeds) != PREREGISTERED_SEEDS and not args.exploratory:
        raise SystemExit(f"EXP-012 pre-registers seeds {PREREGISTERED_SEEDS}; got {args.seeds} "
                         "(use --exploratory for anything else)")
    s = summarise(Path(args.root), [parse_rung(r) for r in args.rungs], args.seeds, args.actions,
                  split=args.split)
    text = table(s, args.actions, args.seeds, args.split)
    if args.exploratory:
        text = "**EXPLORATORY: not the pre-registered seed set.**\n\n" + text
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(s, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
