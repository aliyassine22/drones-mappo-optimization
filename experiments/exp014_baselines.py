"""EXP-014: the fine-tuned policy (EXP-012 arm F, label g1t_sf_ft) against two baselines trained or
tuned at each rung: vanilla MAPPO (label b4_sf, B4 reward on the size-free networks, trained from
scratch at the rung) and B3 Lookahead re-tuned by CEM at the rung (scripted b3_lookahead_rt).

Usage: python -m experiments.exp014_baselines --root runs/exp012 --rungs 4@48 5@54 6@60
       [--actions sampled] [--b4-seeds 0 1 2 3] [--split validation]
       [--out results/exp014/baselines_sampled.md]   (split: validation, or test_fast for EXP-015)

Rules (experiments/EXP-014-rung-baselines.md, pre-registered), metric capped time (s):
- F vs B4: Delta = F - B4, two-level bootstrap (seeds of each arm drawn independently, missions
  shared; 10,000 resamples, seed 0); **F better** iff the 95% interval lies below 0 and at least
  80% of F's seeds (4 of 4) have a mean below B4's mean over seeds (eval.compare's claim rule).
  B4 better: the same in the other direction.
- F vs CEM: Delta = seed-mean F - CEM, mission-level paired bootstrap (10,000 resamples, seed 0);
  **F better** iff the interval lies below 0 and every F seed's mean is below CEM's mean (the
  EXP-012 H3 rule); CEM better iff the interval lies above 0 and every F seed is above.
Inputs are checked: F runs as in experiments/exp012_transfer.py (done.json, source seed,
pre-registered fine-tune config); B4 runs' done.json, config (B4 reward, size-free flags, 2e6
steps, trained at the rung, no fine-tune source); CEM evaluated at the rung with that rung's
weights; same missions and radios everywhere, full validation split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.bootstrap import claim_supported, paired_difference, seeds_agreeing, two_level_difference
from eval.rl_eval import read_results
from experiments.exp012_transfer import (PREREGISTERED_SEEDS, SPLITS, load_rung, parse_rung,
                                         rung_dir, split_label)

B4_FLAGS = ["actor.no_drone_id", "critic.pooled", "net.size_free"]
B4_BUDGET = 2_000_000
CEM = "b3_lookahead_rt"


def _key(arrays):
    return tuple(arrays["ids"]), tuple(arrays["radios"])


def b4_expected_config(n: int, size: int) -> dict:
    """The pre-registered B4 run configuration (configs/b4_sf.yaml + base.yaml at the rung),
    without the per-run keys seed and device."""
    from algos.train import config_dict, load_config
    cfg = config_dict(load_config("configs/b4_sf.yaml", drones=n, size=size))
    return {k: v for k, v in cfg.items() if k not in ("seed", "device")}


def load_b4(base: Path, n: int, size: int, seeds, actions: str, split: str = "validation") -> dict:
    out = {}
    for s in seeds:
        d = base / "b4_sf" / f"seed{s}"
        header, arrays = read_results(d / f"eval_{split}_{actions}.npz")
        if not (d / "done.json").exists():
            raise SystemExit(f"{d}: done.json missing; cannot check the evaluated checkpoint")
        done = json.loads((d / "done.json").read_text(encoding="utf-8"))
        if done["final_sha256"] != header["checkpoint_sha256"]:
            raise SystemExit(f"{d}: evaluated checkpoint does not match done.json")
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        expect = b4_expected_config(n, size)
        bad = {k: (cfg.get(k, "<missing>"), v) for k, v in expect.items() if cfg.get(k, "<missing>") != v}
        if bad or cfg.get("seed") != s:
            raise SystemExit(f"{d}: not the pre-registered B4 run (configs/b4_sf.yaml at "
                             f"{n} drones / {size} m): {bad or ''} seed {cfg.get('seed')}")
        if (header.get("drones"), header.get("size")) != (n, size) or not header["full_split"] \
                or header["split"] != split:
            raise SystemExit(f"{d}: evaluation is not the full {split} split at {n} drones / {size} m")
        if header["actions"] != actions or header.get("seed") != s:
            raise SystemExit(f"{d}: actions {header['actions']} / seed {header.get('seed')}")
        out[s] = arrays
    return out


def load_cem(base: Path, n: int, size: int, split: str = "validation") -> dict:
    header, arrays = read_results(base / "scripted" / f"eval_{split}_{CEM}.npz")
    if (header.get("drones"), header.get("size")) != (n, size) or not header["full_split"] \
            or header["split"] != split:
        raise SystemExit(f"{base}: {CEM} not evaluated on the full {split} split at {n} drones / {size} m")
    if f"weights/lookahead-n{n}-s{size}.npy" not in (header.get("policy_files") or {}):
        raise SystemExit(f"{base}: {CEM} was not evaluated with the weights tuned at this rung")
    return arrays


def summarise(root: Path, rungs, seeds, b4_seeds, actions: str, resamples: int = 10_000,
              split: str = "validation") -> dict:
    out = {}
    for n, size in rungs:
        base = root / rung_dir(n, size)
        learned, heuristics = load_rung(root, n, size, seeds, actions, split)
        h_means = {p: float(np.asarray(a["capped_s"], float).mean()) for p, a in heuristics.items()}
        best_h = min(h_means, key=h_means.get)
        f = learned["F"]
        b4 = load_b4(base, n, size, b4_seeds, actions, split)
        cem = load_cem(base, n, size, split)
        ref = _key(f[seeds[0]])
        if any(_key(a) != ref for a in [*b4.values(), cem]):
            raise SystemExit(f"{base}: other missions or radios")
        F = np.stack([np.asarray(f[s]["capped_s"], float) for s in seeds])
        B = np.stack([np.asarray(b4[s]["capped_s"], float) for s in b4_seeds])
        Cm = np.asarray(cem["capped_s"], float)
        i_b = two_level_difference(F, B, resamples, 0)
        agree_f, k = seeds_agreeing(F, B, "lower")
        agree_b, kb = seeds_agreeing(B, F, "lower")
        i_c = paired_difference(F.mean(0), Cm, resamples, 0)
        seed_means = F.mean(axis=(1, 2))
        row = {"F": {"capped_s": float(F.mean()), "seed_sd": float(seed_means.std(ddof=1)),
                     "detection": float(np.mean([np.asarray(f[s]["found"], float).mean()
                                                 for s in seeds]))},
               "B4": {"capped_s": float(B.mean()),
                      "seed_sd": float(B.mean(axis=(1, 2)).std(ddof=1)) if len(b4_seeds) > 1 else 0.0,
                      "detection": float(np.mean([np.asarray(b4[s]["found"], float).mean()
                                                  for s in b4_seeds]))},
               "best_heuristic": {"policy": best_h, "capped_s": h_means[best_h]},
               "CEM": {"capped_s": float(Cm.mean()),
                       "detection": float(np.asarray(cem["found"], float).mean())},
               "F_vs_B4": {"diff": i_b.mean, "low": i_b.low, "high": i_b.high,
                           "F_seeds_better": agree_f, "B4_seeds_better": agree_b,
                           "F_better": bool(claim_supported(i_b, agree_f, k, "lower")),
                           # mirror of the F rule: interval above 0 and >= 80% of B4's seeds
                           # below F's mean over seeds
                           "B4_better": bool(i_b.low > 0 and agree_b >= np.ceil(0.8 * kb))},
               "F_vs_CEM": {"diff": i_c.mean, "low": i_c.low, "high": i_c.high,
                            "F_seeds_better": int((seed_means < Cm.mean()).sum()),
                            "F_better": bool(i_c.high < 0 and (seed_means < Cm.mean()).all()),
                            "CEM_better": bool(i_c.low > 0 and (seed_means > Cm.mean()).all())}}
        out[f"{n}@{size}"] = row
    return out


def table(s: dict, actions: str, seeds, b4_seeds, split: str = "validation") -> str:
    lines = [f"# EXP-014: fine-tuned (F) vs rung-trained baselines ({actions} actions; F seeds "
             f"{', '.join(map(str, seeds))}, B4 seeds {', '.join(map(str, b4_seeds))}; "
             f"{split_label(split)})", "",
             "| rung | F capped s (SD) | F det. | B4 capped s (SD) | B4 det. | CEM capped s | CEM det. | "
             "best untuned heuristic | "
             "F - B4 [95%, two-level] | F better / B4 better | F - CEM [95%, missions] | "
             "F better / CEM better |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rung, r in s.items():
        a, c = r["F_vs_B4"], r["F_vs_CEM"]
        yn = lambda x: "yes" if x else "no"  # noqa: E731
        lines.append(
            f"| {rung} m | {r['F']['capped_s']:.2f} ({r['F']['seed_sd']:.2f}) | {r['F']['detection']:.3f} | "
            f"{r['B4']['capped_s']:.2f} ({r['B4']['seed_sd']:.2f}) | {r['B4']['detection']:.3f} | "
            f"{r['CEM']['capped_s']:.2f} | {r['CEM']['detection']:.3f} | "
            f"{r['best_heuristic']['capped_s']:.2f} ({r['best_heuristic']['policy']}) | "
            f"{a['diff']:+.2f} [{a['low']:+.2f}, {a['high']:+.2f}] ({a['F_seeds_better']} seeds) | "
            f"{yn(a['F_better'])} / {yn(a['B4_better'])} | "
            f"{c['diff']:+.2f} [{c['low']:+.2f}, {c['high']:+.2f}] ({c['F_seeds_better']} seeds) | "
            f"{yn(c['F_better'])} / {yn(c['CEM_better'])} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--rungs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=PREREGISTERED_SEEDS)
    ap.add_argument("--b4-seeds", nargs="+", type=int, default=PREREGISTERED_SEEDS)
    ap.add_argument("--actions", default="sampled", choices=["sampled", "mode"])
    ap.add_argument("--split", default="validation", choices=SPLITS)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    if sorted(args.seeds) != PREREGISTERED_SEEDS:
        raise SystemExit(f"F uses the pre-registered seeds {PREREGISTERED_SEEDS}; got {args.seeds}")
    s = summarise(Path(args.root), [parse_rung(r) for r in args.rungs], args.seeds,
                  args.b4_seeds, args.actions, split=args.split)
    text = table(s, args.actions, args.seeds, args.b4_seeds, args.split)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(s, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
