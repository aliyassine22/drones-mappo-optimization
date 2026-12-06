"""Train one run from a YAML config, with logging and resumable checkpoints.

Usage: python -m algos.train --config configs/b4_mappo.yaml --seed 0 --out runs/b4/seed0
       [--budget N] [--device cuda] [--stop-after-updates K] [--snapshot-every 25]

Outputs in --out: manifest_train*.json (one per invocation), config.json (written once; a
resume with a different config is refused, `device` excepted), log.jsonl, checkpoint.pt (resume),
snapshots/uNNNN.pt (actor only, for learning-curve evaluation), final.pt and done.json (only
when the budget is reached).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

import torch
import yaml

from algos.atomic import atomic_save, atomic_write_text
from algos.mappo import Config, Trainer
from eval.provenance import config_hash, file_sha256, write_manifest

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
    return Config(**data)  # Config validates method, difficulty and flag names


def config_dict(cfg: Config) -> dict:
    """The config as plain JSON types (tuples become lists), as stored in config.json."""
    return json.loads(json.dumps({f.name: getattr(cfg, f.name) for f in fields(cfg)}))


def config_differences(saved: dict, new: dict, ignore=("device",)) -> list:
    """Keys whose values differ between two config dicts (missing keys count as different)."""
    return sorted(k for k in set(saved) | set(new)
                  if k not in ignore and saved.get(k, "<missing>") != new.get(k, "<missing>"))


def check_or_write_config(out: Path, cfg: Config) -> dict:
    """Write config.json if absent; otherwise refuse when the new config differs from it."""
    path, new = out / "config.json", config_dict(cfg)
    if not path.exists():
        atomic_write_text(path, json.dumps(new, indent=1))
        return new
    saved = json.loads(path.read_text(encoding="utf-8"))
    diff = config_differences(saved, new)
    if diff:
        lines = [f"  {k}: saved {saved.get(k, '<missing>')!r} != new {new.get(k, '<missing>')!r}"
                 for k in diff]
        raise SystemExit(f"refusing to resume {out}: config differs from the saved config.json "
                         f"in {len(diff)} key(s):\n" + "\n".join(lines)
                         + "\nUse a new --out directory for a different configuration.")
    return new


def trim_log(path: Path, last_update: int) -> int:
    """Drop rows with update > last_update (they are redone after a resume). Returns the count."""
    if not path.exists():
        return 0
    rows = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    keep = [ln for ln in rows if json.loads(ln)["update"] <= last_update]
    if len(keep) != len(rows):
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(ln + "\n" for ln in keep), encoding="utf-8")
        tmp.replace(path)
    return len(rows) - len(keep)


def total_minutes(path: Path) -> float:
    """Training minutes summed over the log rows (all sessions of a resumed run)."""
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return sum(r["t_rollout"] + r["t_update"] for r in rows) / 60.0


def save_snapshot(trainer: Trainer, path: Path) -> None:
    """Actor-only weights (loadable through state["actor"]) for learning-curve evaluation."""
    atomic_save({"actor": trainer.actor.state_dict(), "steps": trainer.steps,
                "updates": trainer.updates, "cfg": config_dict(trainer.cfg)}, path)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--device")
    parser.add_argument("--missions", type=int)
    parser.add_argument("--drones", type=int, help="team size (scalable teams)")
    parser.add_argument("--size", type=int, help="map side in m (EXP-012)")
    parser.add_argument("--stop-after-updates", type=int)
    parser.add_argument("--init-from", help="EXP-012 fine-tuning: a finished run's final.pt "
                        "(its sha256 is stored in config.json as init_sha256)")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--snapshot-every", type=int, default=25,
                        help="save snapshots/uNNNN.pt every N updates (0 = never)")
    args = parser.parse_args(argv)
    init = {}
    if args.init_from:
        init = {"init_from": str(Path(args.init_from).resolve()),
                "init_sha256": file_sha256(args.init_from)}
    cfg = load_config(args.config, seed=args.seed, budget=args.budget, device=args.device,
                      missions=args.missions, drones=args.drones, size=args.size, **init)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    check_or_write_config(out, cfg)
    trainer = Trainer(cfg)
    ckpt = out / "checkpoint.pt"
    resumed_from = None
    if ckpt.exists():
        trainer.load(ckpt)
        resumed_from = trainer.updates
        print(f"resumed at update {trainer.updates}, {trainer.steps} steps", flush=True)
    log_path = out / "log.jsonl"
    dropped = trim_log(log_path, trainer.updates)
    if dropped:
        print(f"dropped {dropped} log row(s) after update {trainer.updates} (redone)", flush=True)
    write_manifest(out, "train", {
        "config_hash": config_hash(config_dict(cfg)), "seed": cfg.seed, "budget": cfg.budget,
        "method": cfg.method, "difficulty": cfg.difficulty, "device": str(trainer.device),
        "resumed_from_update": resumed_from,
        "resumed_checkpoint_sha256": file_sha256(ckpt) if resumed_from is not None else None})
    log = log_path.open("a", encoding="utf-8")

    class Stop(Exception):
        pass

    def callback(t, row):
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"u{row['update']:4d} steps {round(row['steps']):8d} found {row['found']:.3f} "
              f"crash {row['crash']:.3f} time {row['time_s']:5.1f} ret {row['return']:+.3f} "
              f"kl {row['kl']:.4f} clip {row['clipfrac']:.3f} ent {row['entropy']:.3f} "
              f"ev {row['explained_variance']:+.2f} ({row['t_rollout']:.1f}+{row['t_update']:.1f} s)",
              flush=True)
        if row["update"] % args.checkpoint_every == 0:
            t.save(ckpt)
        if args.snapshot_every and row["update"] % args.snapshot_every == 0:
            save_snapshot(t, out / "snapshots" / f"u{row['update']:04d}.pt")
        if args.stop_after_updates and row["update"] >= args.stop_after_updates:
            raise Stop

    try:
        trainer.train(callback)
    except Stop:
        pass
    trainer.save(ckpt)
    log.close()
    if trainer.steps >= cfg.budget:
        final = out / "final.pt"
        if not final.exists():
            trainer.save(final)
        minutes = total_minutes(log_path)
        done = {"steps": trainer.steps, "updates": trainer.updates, "minutes": minutes,
                "final_sha256": file_sha256(final)}
        if not (out / "done.json").exists():
            atomic_write_text(out / "done.json", json.dumps(done, indent=1))
        print(f"DONE {cfg.method} seed {cfg.seed}: {trainer.steps} steps, {trainer.updates} "
              f"updates, {minutes:.1f} min, final.pt sha256 {done['final_sha256'][:12]}", flush=True)
    else:
        print(f"STOPPED at update {trainer.updates}, {trainer.steps} of {cfg.budget} steps "
              "(not done; rerun the same command to resume)", flush=True)


if __name__ == "__main__":
    main()
