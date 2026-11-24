"""Run the candidates of EXP-000 sequentially and evaluate them on validation.

Usage: python -m experiments.run_pilots --seed 900 --candidates A B C D E --out runs/exp000
Writes runs/exp000/<ID>_seed<seed>/ and results.json. Training uses pilot seeds only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from algos.mappo import Trainer
from algos.train import load_config
from eval.rl_eval import evaluate, summarize
from eval.splits import split_ids

CANDIDATES = {"A": {}, "B": {"minibatches": 4}, "C": {"minibatches": 4, "epochs": 10},
              "D": {"lr": 1e-3}, "E": {"minibatches": 4, "lr": 1e-3}}


def run_candidate(name: str, seed: int, out: Path, budget, missions: int) -> dict:
    folder = out / f"{name}_seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/b4_mappo.yaml", seed=seed, budget=budget, **CANDIDATES[name])
    (folder / "config.json").write_text(json.dumps(
        {k: getattr(cfg, k) for k in cfg.__dataclass_fields__}, indent=1), encoding="utf-8")
    trainer = Trainer(cfg)
    log = (folder / "log.jsonl").open("w", encoding="utf-8")

    def callback(t, row):
        log.write(json.dumps(row) + "\n")
        log.flush()
        if row["update"] % 10 == 0:
            print(f"{name} u{row['update']} steps {row['steps']} found {row['found']:.3f} "
                  f"kl {row['kl']:.4f} clip {row['clipfrac']:.3f} ent {row['entropy']:.2f}", flush=True)

    rows = trainer.train(callback)
    trainer.save(folder / "final.pt")
    log.close()
    ids = np.array(split_ids("validation"))[:missions]
    result = {"candidate": name, "seed": seed, "updates": len(rows),
              "kl": float(np.mean([r["kl"] for r in rows])),
              "clipfrac": float(np.mean([r["clipfrac"] for r in rows])),
              "ev_last10": float(np.mean([r["explained_variance"] for r in rows[-10:]])),
              "found_last10": float(np.mean([r["found"] for r in rows[-10:]])),
              "minutes": float(sum(r["t_rollout"] + r["t_update"] for r in rows) / 60)}
    for label, greedy in (("sample", False), ("mode", True)):
        result[label] = summarize(evaluate(folder / "final.pt", ids, greedy=greedy, device="cuda"))
    (folder / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"RESULT {name} seed {seed}: kl {result['kl']:.4f} clip {result['clipfrac']:.3f} "
          f"sample capped {result['sample']['all']['capped_s']:.2f} det {result['sample']['all']['detection']:.3f} "
          f"mode capped {result['mode']['all']['capped_s']:.2f} det {result['mode']['all']['detection']:.3f}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=900)
    parser.add_argument("--candidates", nargs="+", default=list(CANDIDATES))
    parser.add_argument("--out", default="runs/exp000")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--missions", type=int, default=500)
    args = parser.parse_args()
    out = Path(args.out)
    for name in args.candidates:
        run_candidate(name, args.seed, out, args.budget, args.missions)


if __name__ == "__main__":
    main()
