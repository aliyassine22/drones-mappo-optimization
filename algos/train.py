"""Train one run from a YAML config, with logging and resumable checkpoints.

Usage: python -m algos.train --config configs/b4_mappo.yaml --seed 0 --out runs/b4/seed0
       [--budget N] [--device cuda] [--stop-after-updates K]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

import yaml

from algos.mappo import Config, Trainer

ROOT = Path(__file__).resolve().parents[1]


def load_config(path, **overrides) -> Config:
    """Merge base.yaml, the experiment file and overrides into a Config."""
    data = {}
    base = ROOT / "configs" / "base.yaml"
    for p in (base, Path(path)):
        loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        data.update(loaded)
    data.update({k: v for k, v in overrides.items() if v is not None})
    unknown = set(data) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    if "radios" in data:
        data["radios"] = tuple(data["radios"])
    return Config(**data)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--device")
    parser.add_argument("--missions", type=int)
    parser.add_argument("--stop-after-updates", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    args = parser.parse_args(argv)
    cfg = load_config(args.config, seed=args.seed, budget=args.budget, device=args.device,
                      missions=args.missions)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(
        {f.name: getattr(cfg, f.name) for f in fields(cfg)}, indent=1), encoding="utf-8")
    trainer = Trainer(cfg)
    ckpt = out / "checkpoint.pt"
    if ckpt.exists():
        trainer.load(ckpt)
        print(f"resumed at update {trainer.updates}, {trainer.steps} steps", flush=True)
    log = (out / "log.jsonl").open("a", encoding="utf-8")

    class Stop(Exception):
        pass

    def callback(t, row):
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"u{row['update']:4d} steps {row['steps']:8d} found {row['found']:.3f} "
              f"crash {row['crash']:.3f} time {row['time_s']:5.1f} ret {row['return']:+.3f} "
              f"kl {row['kl']:.4f} clip {row['clipfrac']:.3f} ent {row['entropy']:.3f} "
              f"ev {row['explained_variance']:+.2f} ({row['t_rollout']:.1f}+{row['t_update']:.1f} s)",
              flush=True)
        if row["update"] % args.checkpoint_every == 0:
            t.save(ckpt)
        if args.stop_after_updates and row["update"] >= args.stop_after_updates:
            raise Stop

    try:
        trainer.train(callback)
    except Stop:
        pass
    trainer.save(ckpt)
    if trainer.steps >= cfg.budget:
        trainer.save(out / "final.pt")
    log.close()


if __name__ == "__main__":
    main()
