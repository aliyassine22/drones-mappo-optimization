"""EXP-017 (G3) analysis: the pre-registered decision rule plus the send-rule controls.

Usage: python -m experiments.exp017_analysis ROOT [--out results/exp017/analysis.md]
ROOT holds the Modal layout <label>_seed<s>/<label>/seed<s>/eval_validation_<stem>.npz.

Metric 1: capped time (s, lower is better). Metric 2: bytes sent per mission (lower is better).
Statistics: eval.bootstrap.two_level_difference (seeds, then missions as clusters; 10,000
resamples, seed 0) and seeds_agreeing; a claim needs the interval on the improving side and
4/4 seeds (claim_supported). Rule (EXP-017, written before the runs):
  keep G3 if (a) upper end of g3 - parent capped-time interval <= +0.30 s and (b) a bytes claim
  (g3 - parent < 0); drop if (a) fails; inconclusive if (a) holds and (b) does not.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.bootstrap import claim_supported, seeds_agreeing, two_level_difference
from eval.rl_eval import read_results

SEEDS = (0, 1, 2, 3)
ARMS = ("g1t_priv", "g3a_priv", "g3_priv")
MARGIN = 0.30


def load(root: Path, label: str, stem: str, key: str) -> tuple:
    """(seeds, radios, missions) array of `key` and the headers, refusing mismatched missions."""
    arrays, headers = [], []
    for s in SEEDS:
        f = root / f"{label}_seed{s}" / label / f"seed{s}" / f"eval_validation_{stem}.npz"
        header, a = read_results(f)
        if header.get("seed") != s or header.get("split") != "validation" or not header.get("full_split"):
            raise SystemExit(f"{f}: unexpected header (seed/split/full_split)")
        arrays.append(a)
        headers.append(header)
    ids = arrays[0]["ids"]
    for a in arrays[1:]:
        if not np.array_equal(a["ids"], ids) or list(a["radios"]) != list(arrays[0]["radios"]):
            raise SystemExit(f"{label} {stem}: seeds were evaluated on different missions/radios")
    return np.stack([a[key] for a in arrays]).astype(float), headers, ids


def diff(a, b, better="lower") -> dict:
    iv = two_level_difference(a, b)
    agree, n = seeds_agreeing(a, b, better)
    return {"mean": iv.mean, "low": iv.low, "high": iv.high, "agree": int(agree), "seeds": int(n),
            "claim": bool(claim_supported(iv, agree, n, better))}


def fmt(d: dict, unit: str = "s", nd: int = 2) -> str:
    return (f"{d['mean']:+.{nd}f} {unit} [{d['low']:+.{nd}f}, {d['high']:+.{nd}f}], "
            f"{d['agree']}/{d['seeds']} seeds{' (claim)' if d['claim'] else ''}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="results/exp017/analysis.md")
    args = ap.parse_args(argv)
    root = Path(args.root)
    data, ids0 = {}, None
    for arm in ARMS:
        stems = ("sampled", "mode") + (("sampled_always", "sampled_never") if arm != "g1t_priv" else ())
        for stem in stems:
            t, headers, ids = load(root, arm, stem, "capped_s")
            b, _, _ = load(root, arm, stem, "sent")
            f, _, _ = load(root, arm, stem, "found")
            if ids0 is None:
                ids0 = ids
            elif not np.array_equal(ids, ids0):
                raise SystemExit("arms were evaluated on different missions")
            commits = {(h.get("provenance") or {}).get("git_commit") for h in headers}
            data[(arm, stem)] = {"time": t, "bytes": b, "found": f, "commits": commits}

    lines = ["# EXP-017 analysis (validation, 1000 missions x 5 radios, seeds 0-3)", ""]
    lines.append("Evaluation commits: " + ", ".join(sorted({c for v in data.values() for c in v["commits"] if c})))
    lines += ["", "## Per seed (sampled actions)", "",
              "| arm / send rule | capped time (s) per seed | mean | bytes per mission (mean) | detection |",
              "|---|---|---|---|---|"]
    summary = {}
    for (arm, stem), v in data.items():
        per_seed = v["time"].mean(axis=(1, 2))
        summary[f"{arm}/{stem}"] = {"time_per_seed": per_seed.round(3).tolist(),
                                    "time": float(per_seed.mean()), "bytes": float(v["bytes"].mean()),
                                    "detection": float(v["found"].mean())}
        if stem == "mode":
            continue
        lines.append(f"| {arm} / {stem} | {', '.join(f'{x:.2f}' for x in per_seed)} | "
                     f"{per_seed.mean():.2f} | {v['bytes'].mean():.0f} | {v['found'].mean():.3f} |")

    p, a3, g3 = (data[(x, "sampled")] for x in ARMS)
    res = {
        "g3_vs_parent_time": diff(g3["time"], p["time"]),
        "g3_vs_parent_bytes": diff(g3["bytes"], p["bytes"]),
        "g3a_vs_parent_time": diff(a3["time"], p["time"]),
        "g3a_vs_parent_bytes": diff(a3["bytes"], p["bytes"]),
        "g3_vs_g3a_time": diff(g3["time"], a3["time"]),
        "g3_vs_g3a_bytes": diff(g3["bytes"], a3["bytes"]),
        "g3_vs_parent_time_mode": diff(data[("g3_priv", "mode")]["time"], data[("g1t_priv", "mode")]["time"]),
    }
    for arm in ("g3a_priv", "g3_priv"):
        learned, always, never = (data[(arm, s)] for s in ("sampled", "sampled_always", "sampled_never"))
        res[f"{arm}_learned_vs_always_time"] = diff(learned["time"], always["time"])
        res[f"{arm}_learned_vs_always_bytes"] = diff(learned["bytes"], always["bytes"])
        res[f"{arm}_never_vs_always_time"] = diff(never["time"], always["time"])

    a_ok = res["g3_vs_parent_time"]["high"] <= MARGIN
    b_ok = res["g3_vs_parent_bytes"]["claim"]
    decision = "KEEP" if (a_ok and b_ok) else ("DROP" if not a_ok else "INCONCLUSIVE")
    lines += ["", "## Pre-registered decision", "",
              f"- (a) non-inferiority, G3 - parent capped time: {fmt(res['g3_vs_parent_time'])}; "
              f"upper end {'<=' if a_ok else '>'} +{MARGIN:.2f} s -> {'holds' if a_ok else 'fails'}",
              f"- (b) bytes, G3 - parent: {fmt(res['g3_vs_parent_bytes'], 'bytes', 0)} -> "
              f"{'claim' if b_ok else 'no claim'}",
              f"- **Decision by the rule: {decision}**", "",
              "## Credit attribution and other comparisons (sampled unless noted)", ""]
    labels = {"g3a_vs_parent_time": "G3a - parent, time", "g3a_vs_parent_bytes": "G3a - parent, bytes",
              "g3_vs_g3a_time": "G3 - G3a, time", "g3_vs_g3a_bytes": "G3 - G3a, bytes",
              "g3_vs_parent_time_mode": "G3 - parent, time (mode actions)",
              "g3a_priv_learned_vs_always_time": "G3a learned send - always-send, time",
              "g3a_priv_learned_vs_always_bytes": "G3a learned send - always-send, bytes",
              "g3a_priv_never_vs_always_time": "G3a never-send - always-send, time (value of communication)",
              "g3_priv_learned_vs_always_time": "G3 learned send - always-send, time",
              "g3_priv_learned_vs_always_bytes": "G3 learned send - always-send, bytes",
              "g3_priv_never_vs_always_time": "G3 never-send - always-send, time (value of communication)"}
    for k, name in labels.items():
        unit, nd = ("bytes", 0) if k.endswith("bytes") else ("s", 2)
        lines.append(f"- {name}: {fmt(res[k], unit, nd)}")
    lines += ["", "Controls (always/never) are not part of the decision rule (EXP-017 item 5).",
              "Seeds of different arms are independent; the bootstrap does not pair them.", ""]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps({"decision": decision, "results": res,
                                                    "summary": summary}, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
