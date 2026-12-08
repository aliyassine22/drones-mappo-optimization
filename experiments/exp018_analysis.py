"""EXP-018 analysis: hand-written send rule (on_new) vs G3's learned send rule, and scripted refs.

Usage: python -m experiments.exp018_analysis [--exp012 runs/exp012/vol] [--exp013 runs/exp013/vol]
Same statistics as EXP-017 (two-level bootstrap, 10,000 resamples; seeds unpaired).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.bootstrap import paired_difference, seeds_agreeing, two_level_difference
from eval.rl_eval import read_results

SEEDS = (0, 1, 2, 3)


def rl(root, label, stem, nested):
    out = {}
    for key in ("capped_s", "sent", "found"):
        arrs = []
        for s in SEEDS:
            d = Path(root) / (f"{label}_seed{s}/{label}/seed{s}" if nested else f"{label}/seed{s}")
            h, a = read_results(d / f"eval_validation_{stem}.npz")
            arrs.append(a[key])
            ids = a["ids"]
        out[key] = np.stack(arrs).astype(float)
    out["ids"] = ids
    return out


def scripted(root, name):
    p = Path(root) / f"eval_validation_{name}.npz"
    if not p.exists():
        return None
    _, a = read_results(p)
    return {k: a[k].astype(float) for k in ("capped_s", "sent", "found")} | {"ids": a["ids"]}


def diff(a, b):
    iv = two_level_difference(a, b)
    ag, n = seeds_agreeing(a, b, "lower")
    return f"{iv.mean:+.2f} [{iv.low:+.2f}, {iv.high:+.2f}], {ag}/{n} seeds lower"


def diff_bytes(a, b):
    iv = two_level_difference(a, b)
    ag, n = seeds_agreeing(a, b, "lower")
    return f"{iv.mean:+.0f} [{iv.low:+.0f}, {iv.high:+.0f}], {ag}/{n} seeds lower"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp012", default="runs/exp012/vol")
    ap.add_argument("--exp013", default="runs/exp013/vol")
    ap.add_argument("--out", default="results/exp018/analysis.md")
    a = ap.parse_args(argv)
    arms = {
        "G1-T, always sends (EXP-017)": rl(a.exp012, "g1t_priv", "sampled", True),
        "G1-T + hand-written on_new rule": rl(a.exp013, "g1t_priv", "sampled_on_new", False),
        "G3, learned send (EXP-017)": rl(a.exp012, "g3_priv", "sampled", True),
        "G3 actor + hand-written on_new rule": rl(a.exp013, "g3_priv", "sampled_on_new", False),
    }
    ids = next(iter(arms.values()))["ids"]
    for k, v in arms.items():
        assert np.array_equal(v["ids"], ids), k
    lines = ["# EXP-018 analysis (private variant, validation 1000 missions x 5 radios, seeds 0-3, sampled)", "",
             "| Policy | Time per seed (s) | Mean time (s) | Bytes / mission | Found |", "|---|---|---|---|---|"]
    for k, v in arms.items():
        ps = v["capped_s"].mean(axis=(1, 2))
        lines.append(f"| {k} | {' · '.join(f'{x:.2f}' for x in ps)} | {ps.mean():.2f} | {v['sent'].mean():.0f} | {v['found'].mean():.3f} |")
    g3, rule, parent, g3rule = (arms[k] for k in ("G3, learned send (EXP-017)", "G1-T + hand-written on_new rule",
                                                  "G1-T, always sends (EXP-017)", "G3 actor + hand-written on_new rule"))
    lines += ["", "## Comparisons (difference = first - second; two-level bootstrap 95% interval)", "",
              f"- G3 (learned send) - G1-T with on_new, time: {diff(g3['capped_s'], rule['capped_s'])}",
              f"- G3 (learned send) - G1-T with on_new, bytes: {diff_bytes(g3['sent'], rule['sent'])}",
              f"- G1-T with on_new - G1-T always, time: {diff(rule['capped_s'], parent['capped_s'])}",
              f"- G1-T with on_new - G1-T always, bytes: {diff_bytes(rule['sent'], parent['sent'])}",
              f"- G3 actor with on_new - G3 learned send, time: {diff(g3rule['capped_s'], g3['capped_s'])}",
              f"- G3 actor with on_new - G3 learned send, bytes: {diff_bytes(g3rule['sent'], g3['sent'])}"]
    sc_root = Path(a.exp013) / "scripted"
    sc_old = Path(a.exp012) / "scripted"
    rows = []
    for name in ("b2_radio_greedy", "b3_transit", "b3_lookahead", "b3_miss_likelihood"):
        r = {"always": scripted(sc_old, name), "on_new": scripted(sc_root, f"{name}_comm-on_new"),
             "never": scripted(sc_root, f"{name}_comm-never")}
        cells = []
        for rr in ("always", "on_new", "never"):
            x = r[rr]
            cells.append("—" if x is None else f"{x['capped_s'].mean():.2f} s / {x['sent'].mean():.0f} B")
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
        if r["on_new"] is not None and r["always"] is not None:
            iv = paired_difference(r["on_new"]["capped_s"], r["always"]["capped_s"])
            rows.append(f"|  ↳ on_new − always, time | {iv.mean:+.2f} [{iv.low:+.2f}, {iv.high:+.2f}] (mission bootstrap) | | |")
    lines += ["", "## Scripted references (time / bytes per mission)", "",
              "| Policy | always (EXP-017) | on_new | never |", "|---|---|---|---|", *rows]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
