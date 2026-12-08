"""Evaluate a trained actor on a seed split under all five radio conditions.

Usage: python -m eval.rl_eval RUN_DIR --split validation --actions sampled|mode
       [--checkpoint PATH] [--device cpu|cuda] [--limit N] [--batch N] [--drones N]
       [--i-know-this-reuses-test] [--comm policy|always|never|on_new]
Writes RUN_DIR/eval_<split>_<actions>.json (header + summary) and .npz (per-mission, per-radio
arrays), and appends to the evaluation ledger. Test splits: full split only, once per checkpoint
and deployment (action rule, task variant, team size, map; ledger.method_key; guide 9.1). Physics follows the split (test_bullet and legacy: PyBullet).
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import torch

from algos.critics import Actor, ActorComm
from algos.mappo import ActorPolicy
from algos.scalable import IdFreeActor, SizeFreeActor
from sim.arena import arena, check_size
from sim.constants import DRONES
from sim.team import check as check_drones
from eval import ledger
from eval.run_matrix import Outcome, run_crossed
from eval.splits import SPLITS, split_ids

ACTIONS = ("sampled", "mode")
TEST_SPLITS = ledger.TEST_SPLITS
# Per-mission arrays saved for every evaluation, each (radios, missions).
FIELDS = ("found", "crashed", "time", "capped_s", "returns", "duplicate", "searches", "coverage",
          "sent", "received", "duplicate_scans")


def physics_for(split: str) -> str:
    """The physics a split is evaluated with: PyBullet for test_bullet and legacy."""
    if split not in SPLITS or split == "train":
        raise ValueError(f"unknown evaluation split {split!r}")
    return "bullet" if split in ("test_bullet", "legacy") else "fast"


def summarize(results: dict) -> dict:
    """Per-radio and overall means of the metrics of guide 9.3."""
    out = {}
    for radio, o in results.items():
        out[radio] = {"detection": float(o.found.mean()), "crash": float(o.crashed.mean()),
                      "capped_s": float(o.capped_seconds.mean()),
                      "duplicate_scans": float(o.duplicate_scans.sum() / max(1, o.searches.sum())),
                      "coverage": float(o.coverage.mean()), "sent": float(o.sent.mean())}
    out["all"] = {k: float(np.mean([out[r][k] for r in results])) for k in out["off"]}
    return out


def outcome_arrays(results: dict) -> dict:
    """{radio: Outcome} -> {'ids', 'radios', field: (radios, missions)} for saving."""
    radios = list(results)
    ids = results[radios[0]].ids
    for r in radios:
        if not np.array_equal(results[r].ids, ids):
            raise ValueError("radio conditions were run on different missions")

    def get(o: Outcome, k: str):
        return o.capped_seconds if k == "capped_s" else getattr(o, k)

    arrays = {k: np.stack([np.asarray(get(results[r], k)) for r in radios]) for k in FIELDS}
    return {"ids": np.asarray(ids, np.int64), "radios": np.array(radios), **arrays}


def write_results(out_dir, stem: str, results: dict, header: dict) -> dict:
    """Write <stem>.json (header + summary) and <stem>.npz (arrays + header). Returns the JSON."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = {"header": header, "summary": summarize(results)}
    np.savez_compressed(out_dir / f"{stem}.npz", header=np.array(json.dumps(header, default=str)),
                        **outcome_arrays(results))
    (out_dir / f"{stem}.json").write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
    return doc


def read_results(path) -> tuple:
    """(header dict, {name: array}) from an evaluation .npz."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != "header"}
        header = json.loads(str(z["header"]))
    return header, arrays


def id_header(split: str, ids, limit) -> dict:
    """Split, evaluated id range and mission count (refuses ids outside the split)."""
    low, high = SPLITS[split]
    ids = np.asarray(ids)
    if len(ids) == 0 or ids.min() < low or ids.max() >= high:
        raise ValueError(f"mission ids outside split {split}")
    return {"split": split, "split_range": [low, high], "id_first": int(ids.min()),
            "id_last": int(ids.max()), "missions": int(len(ids)), "limit": limit,
            "full_split": len(ids) == high - low}


def size_free(state: dict) -> bool:
    """Whether a checkpoint's networks read any map size (flag net.size_free, EXP-012)."""
    return bool(((state.get("cfg") or {}).get("flags") or {}).get("net.size_free", False))


def id_free(state: dict) -> bool:
    """Whether a checkpoint's actor has no drone-ID input (flag actor.no_drone_id)."""
    return bool(((state.get("cfg") or {}).get("flags") or {}).get("actor.no_drone_id", False))


def load_actor(checkpoint, device="cpu", drones: int = DRONES, size: int = 42):
    """The checkpoint's actor: `Actor`, `IdFreeActor` for runs with actor.no_drone_id,
    `SizeFreeActor` for net.size_free runs, or `ActorComm` for a G3 checkpoint (send head
    `comm.*`, EXP-017).

    An actor with a drone-ID input exists only for the original team and is refused for any
    other `drones`.
    """
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    free = id_free(state)
    if check_drones(drones) != DRONES and not free:
        raise SystemExit(f"{checkpoint}: this actor takes a {DRONES}-wide drone ID and cannot act "
                         f"for {drones} drones (only actor.no_drone_id runs can)")
    if "comm.weight" in state["actor"]:
        if size != 42:
            raise SystemExit(f"{checkpoint}: a G3 actor reads the 42 m grid only")
        actor = ActorComm().to(device)
    elif size_free(state):
        actor = SizeFreeActor().to(device)
    else:
        if size != 42:
            raise SystemExit(f"{checkpoint}: this actor reads the 42 m grid only and cannot act "
                             f"on a {size} m map (only net.size_free runs can)")
        actor = (IdFreeActor if free else Actor)().to(device)
    actor.load_state_dict(state["actor"])
    return actor.eval()


def evaluate(checkpoint, ids, greedy: bool = True, device="cpu", physics="fast",
             difficulty="standard", batch: int = 100, particles: int = 2048,
             drones: int = DRONES, size: int = 42, comm_action: bool = False,
             comm: str = "policy") -> dict:
    """Crossed evaluation of a checkpoint. Returns {radio: Outcome}.

    `greedy=True` takes the mode action, `False` samples from the policy. `drones` is the team
    size of the evaluation (scalable teams), which may differ from the training team size.
    `size` (EXP-012) is the map side; `particles` is the 42 m count, scaled with the map's area
    (sim.arena, Gate S2). G3 runs (`comm_action`, EXP-017): `comm` is the send rule: the
    learned head, always-send, never-send or the hand-written on_new rule.
    """
    actor = load_actor(checkpoint, device, drones, size)
    n_particles = arena(size).particles(particles)
    return run_crossed(ids, lambda n: ActorPolicy(actor, n, particles=n_particles, device=device,
                                                  greedy=greedy, comm=comm),
                       physics=physics, difficulty=difficulty, batch=batch, drones=drones,
                       size=size, comm_action=comm_action)


def resolve_checkpoint(run: Path, checkpoint) -> Path:
    """`--checkpoint` if given, else RUN_DIR/final.pt. Never falls back to checkpoint.pt."""
    path = Path(checkpoint) if checkpoint else run / "final.pt"
    if not path.exists():
        hint = "" if checkpoint else " (training did not finish; checkpoint.pt is not evaluated " \
                                     "unless passed explicitly with --checkpoint)"
        raise SystemExit(f"checkpoint not found: {path}{hint}")
    return path


def run_settings(run: Path, checkpoint: Path, device: str) -> dict:
    """Difficulty, particles and method from config.json, checked against the checkpoint."""
    cfg_path = run / "config.json"
    if not cfg_path.exists():
        raise SystemExit(f"missing {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for key in ("difficulty", "particles", "method"):
        if key not in cfg:
            raise SystemExit(f"{cfg_path} has no {key!r}")
    saved = torch.load(checkpoint, map_location=device, weights_only=False).get("cfg", {})
    for key in ("difficulty", "particles", "method", "seed"):
        if key in saved and key in cfg and saved[key] != cfg[key]:
            raise SystemExit(f"checkpoint {key}={saved[key]!r} differs from config.json "
                             f"{key}={cfg[key]!r}")
    return {"method": cfg["method"], "seed": cfg.get("seed"), "difficulty": cfg["difficulty"],
            "particles": int(cfg["particles"]), "comm_action": bool(cfg.get("comm_action", False)),
            "train_drones": int(cfg.get("drones", DRONES)), "train_size": int(cfg.get("size", 42))}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--split", required=True, choices=[s for s in SPLITS if s != "train"])
    parser.add_argument("--actions", required=True, choices=ACTIONS)
    parser.add_argument("--checkpoint")
    parser.add_argument("--env-variant", default=None,
                        help="evaluate in this environment variant (e.g. a model-mismatch variant "
                             "from sim.constants.MISMATCH); its belief model must equal the run's "
                             "training difficulty")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        choices=["cpu", "cuda"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--drones", type=int, default=None,
                        help="team size of the evaluation (default: the run's training team size); "
                             "other sizes need an actor.no_drone_id run")
    parser.add_argument("--size", type=int, default=None,
                        help="map side of the evaluation in m (default: the run's training map); "
                             "other sizes need a net.size_free run (EXP-012)")
    parser.add_argument("--i-know-this-reuses-test", dest="reuse_test", action="store_true")
    parser.add_argument("--comm", default="policy", choices=["policy", "always", "never", "on_new"],
                        help="send rule: the learned head (G3 runs), always/never, or the "
                             "hand-written on_new rule (EXP-018; any private-variant run)")
    args = parser.parse_args(argv)
    from eval.provenance import file_sha256, write_manifest

    if args.limit is not None and args.split in TEST_SPLITS:
        raise SystemExit(f"--limit is not allowed on {args.split}: test splits are evaluated whole")
    run = Path(args.run)
    checkpoint = resolve_checkpoint(run, args.checkpoint)
    settings = run_settings(run, checkpoint, args.device)
    if args.env_variant:
        from sim.constants import DIFFICULTIES
        if args.env_variant not in DIFFICULTIES:
            raise SystemExit(f"unknown --env-variant {args.env_variant}")
        if DIFFICULTIES[args.env_variant].belief != settings["difficulty"]:
            raise SystemExit(f"--env-variant {args.env_variant} assumes the "
                             f"{DIFFICULTIES[args.env_variant].belief!r} model, but the run was "
                             f"trained on {settings['difficulty']!r}")
        settings = {**settings, "difficulty": args.env_variant}
    if args.comm != "policy" and not settings["comm_action"] and settings["difficulty"] != "private":
        raise SystemExit("--comm rules on a run without comm_action are for the private variant only")
    if args.comm != "policy" and args.split in TEST_SPLITS:
        raise SystemExit("send-rule controls are validation analyses; not run on test splits")
    drones = check_drones(settings["train_drones"] if args.drones is None else args.drones)
    size = check_size(settings["train_size"] if args.size is None else args.size)
    sha = file_sha256(checkpoint)
    ids = np.array(split_ids(args.split))[:args.limit]
    header = {"kind": "rl", "run_dir": str(run.resolve()), "checkpoint": str(checkpoint.resolve()),
              "checkpoint_sha256": sha, **id_header(args.split, ids, args.limit),
              "actions": args.actions, "physics": physics_for(args.split), **settings,
              "comm": args.comm,
              "drones": drones, "size": size,
              "particles_used": arena(size).particles(settings["particles"]),
              "batch": args.batch, "device": args.device,
              "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
                  timespec="seconds")}
    entry = ledger.begin(header, key=ledger.method_key(sha, header), reuse_test=args.reuse_test)
    results = evaluate(checkpoint, ids, greedy=args.actions == "mode", device=args.device,
                       physics=header["physics"], difficulty=settings["difficulty"],
                       batch=args.batch, particles=settings["particles"], drones=drones, size=size,
                       comm_action=settings["comm_action"] or args.comm != "policy", comm=args.comm)
    stem = f"eval_{args.split}_{args.actions}" + ("" if args.comm == "policy" else f"_{args.comm}")
    header["provenance"] = write_manifest(run, stem,
                                          {"device": args.device, "checkpoint_sha256": sha})
    doc = write_results(run, stem, results, header)
    ledger.finish(entry, {"output": str((run / f"{stem}.npz").resolve()),
                          "summary": doc["summary"]["all"]})
    for radio, row in doc["summary"].items():
        print(f"{radio:10s} " + "  ".join(f"{k} {v:.3f}" for k, v in row.items()))


if __name__ == "__main__":
    main()
