"""EXP-015 part B: is the fine-tuned policy's edge over the re-tuned CEM a communication effect?

Usage: python -m experiments.exp015_radio --root runs/exp012 --rungs 4@48 5@54 6@60
       [--split test_fast] [--actions sampled] [--out results/exp015/radio_test_fast_sampled.md]

Rules (experiments/EXP-015-test-confirmation.md, pre-registered), per rung, F = EXP-012 arm F
(g1t_sf_ft, seeds 0-3, seed mean), C = b3_lookahead_rt with that rung's weights, capped time (s),
mission-level paired bootstrap (10,000 resamples, seed 0):
- HR1 (radio off): Delta_off = F - C on the `off` condition only. **CEM faster** iff the 95%
  interval lies above 0 and all 4 F seeds' off means are above C's off mean; **F faster** iff the
  interval lies below 0 and all 4 are below; otherwise no difference shown.
- HR2 (communication dependence): per mission D = (F - C)_off - mean over the four radio-on
  conditions of (F - C). **F's edge depends on communication** iff the 95% interval of mean D lies
  above 0 and D (averaged over missions) is above 0 for each of the 4 F seeds on its own;
  **reverse** iff below 0 and all 4 below; otherwise not shown.
Descriptive: F - C per radio condition with its interval; Bonferroni (6 decisions) intervals for
HR1 and HR2. The validation split was already seen (EXP-014 QA, post hoc), so a validation run of
this script is exploratory and says so; the confirmatory split is test_fast.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.bootstrap import paired_difference
from experiments.exp012_transfer import (PREREGISTERED_SEEDS, SPLITS, load_rung, parse_rung,
                                         rung_dir, split_label)
from experiments.exp014_baselines import load_cem

DECISIONS = 6          # 3 rungs x (HR1, HR2)
OFF = "off"


def radio_split(arrays) -> tuple:
    radios = [str(r) for r in arrays["radios"]]
    if OFF not in radios or len(radios) < 2:
        raise SystemExit(f"radio conditions {radios}: need `off` and at least one radio-on condition")
    off = radios.index(OFF)
    return radios, off, [i for i in range(len(radios)) if i != off]


def interaction(f: np.ndarray, c: np.ndarray, off: int, on: list) -> np.ndarray:
    """Per-mission D = (f - c)_off - mean_on (f - c); f and c are (radios, missions)."""
    d = f - c
    return d[off] - d[on].mean(axis=0)


def summarise(root: Path, rungs, seeds, actions: str, split: str, resamples: int = 10_000) -> dict:
    out = {}
    level_b = 1 - 0.05 / DECISIONS
    for n, size in rungs:
        base = root / rung_dir(n, size)
        learned, _ = load_rung(root, n, size, seeds, actions, split)
        cem = load_cem(base, n, size, split)
        f = learned["F"]
        if any((tuple(f[s]["ids"]), tuple(f[s]["radios"])) != (tuple(cem["ids"]), tuple(cem["radios"]))
               for s in seeds):
            raise SystemExit(f"{base}: F and CEM on other missions or radios")
        radios, off, on = radio_split(cem)
        F = np.stack([np.asarray(f[s]["capped_s"], float) for s in seeds])     # (seeds, radios, missions)
        C = np.asarray(cem["capped_s"], float)
        Fm = F.mean(0)
        i1 = paired_difference(Fm[off:off + 1], C[off:off + 1], resamples, 0)
        i1b = paired_difference(Fm[off:off + 1], C[off:off + 1], resamples, 0, level=level_b)
        seed_off = F[:, off].mean(1)
        c_off = float(C[off].mean())
        d = interaction(Fm, C, off, on)
        zero = np.zeros_like(d)[None]
        i2 = paired_difference(d[None], zero, resamples, 0)
        i2b = paired_difference(d[None], zero, resamples, 0, level=level_b)
        seed_d = np.array([interaction(F[k], C, off, on).mean() for k in range(len(seeds))])
        per_radio = {}
        for r, name in enumerate(radios):
            ir = paired_difference(Fm[r:r + 1], C[r:r + 1], resamples, 0)
            per_radio[name] = {"F": float(Fm[r].mean()), "CEM": float(C[r].mean()),
                               "diff": ir.mean, "low": ir.low, "high": ir.high}
        out[f"{n}@{size}"] = {
            "HR1": {"diff": i1.mean, "low": i1.low, "high": i1.high,
                    "low_bonf": i1b.low, "high_bonf": i1b.high,
                    "F_off": float(Fm[off].mean()), "CEM_off": c_off,
                    "F_seed_off": seed_off.tolist(),
                    "F_seeds_above_CEM": int((seed_off > c_off).sum()),
                    "CEM_faster": bool(i1.low > 0 and (seed_off > c_off).all()),
                    "F_faster": bool(i1.high < 0 and (seed_off < c_off).all())},
            "HR2": {"diff": i2.mean, "low": i2.low, "high": i2.high,
                    "low_bonf": i2b.low, "high_bonf": i2b.high, "F_seed_D": seed_d.tolist(),
                    "F_seeds_positive": int((seed_d > 0).sum()),
                    "depends_on_communication": bool(i2.low > 0 and (seed_d > 0).all()),
                    "reverse": bool(i2.high < 0 and (seed_d < 0).all())},
            "per_radio": per_radio}
    return out


def table(s: dict, actions: str, split: str) -> str:
    yn = lambda x: "yes" if x else "no"  # noqa: E731
    lines = []
    if split != "test_fast":
        lines += [f"**EXPLORATORY: the {split} split was already seen (EXP-014, post hoc); the "
                  "confirmatory split is test_fast.**", ""]
    lines += [f"# EXP-015 B: F vs re-tuned CEM by radio condition ({actions} actions for F, seeds "
              f"0-3; {split_label(split)})", "",
              "| rung | F off | CEM off | HR1 F - CEM, off [95%] | Bonferroni [99.17%] | F seeds above CEM "
              "| CEM faster / F faster | HR2 D [95%] | Bonferroni [99.17%] | F seeds D > 0 | "
              "depends on communication / reverse |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for rung, r in s.items():
        a, b = r["HR1"], r["HR2"]
        lines.append(
            f"| {rung} m | {a['F_off']:.2f} | {a['CEM_off']:.2f} | {a['diff']:+.2f} [{a['low']:+.2f}, "
            f"{a['high']:+.2f}] | [{a['low_bonf']:+.2f}, {a['high_bonf']:+.2f}] | {a['F_seeds_above_CEM']}/4 | "
            f"{yn(a['CEM_faster'])} / {yn(a['F_faster'])} | {b['diff']:+.2f} [{b['low']:+.2f}, "
            f"{b['high']:+.2f}] | [{b['low_bonf']:+.2f}, {b['high_bonf']:+.2f}] | {b['F_seeds_positive']}/4 | "
            f"{yn(b['depends_on_communication'])} / {yn(b['reverse'])} |")
    radios = list(next(iter(s.values()))["per_radio"])
    lines += ["", "Descriptive: F - CEM per radio condition [95%, missions]", "",
              "| rung | " + " | ".join(radios) + " |", "|---|" + "---|" * len(radios)]
    for rung, r in s.items():
        lines.append(f"| {rung} m | " + " | ".join(
            f"{v['diff']:+.2f} [{v['low']:+.2f}, {v['high']:+.2f}]" for v in r["per_radio"].values()) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--rungs", nargs="+", required=True)
    ap.add_argument("--split", default="test_fast", choices=SPLITS)
    ap.add_argument("--actions", default="sampled", choices=["sampled", "mode"])
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    s = summarise(Path(args.root), [parse_rung(r) for r in args.rungs], PREREGISTERED_SEEDS,
                  args.actions, args.split)
    text = table(s, args.actions, args.split)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(s, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
