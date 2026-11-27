"""Resumable, idempotent queue for EXP-001 (B4-B7 x seeds): train, evaluate, scripted references, compare.

Usage: python -m experiments.run_queue --root ROOT [--methods b4 b5 b6 b7] [--seeds 0 1 2 3 4]
       [--device cuda] [--only train|eval|scripted|compare|all] [--status]
--budget / --missions / --eval-limit exist for smoke tests only and are recorded in ROOT/queue_config.json;
mixing different values in one ROOT is refused.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CONFIGS = {"b4": "configs/b4_mappo.yaml", "b5": "configs/b5_ippo.yaml",
           "b6": "configs/b6_shaping.yaml", "b7": "configs/b7_coma.yaml"}
ACTIONS = ("sampled", "mode")


def run_dir(root: Path, method: str, seed: int) -> Path:
    return root / method / f"seed{seed}"


def count_updates(d: Path) -> tuple[int, int]:
    """(updates, steps) from the last line of log.jsonl."""
    p = d / "log.jsonl"
    if not p.exists():
        return 0, 0
    last = None
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                last = json.loads(line)
            except json.JSONDecodeError:
                pass  # partially written final line
    return (int(last.get("update", 0)), int(last.get("steps", 0))) if last else (0, 0)


def run_state(d: Path) -> str:
    if (d / "done.json").exists():
        return "done"
    return "partial" if (d / "log.jsonl").exists() or (d / "checkpoint.pt").exists() else "missing"


def print_status(root: Path, methods, seeds) -> None:
    print(f"root: {root}")
    print(f"{'method':<7}{'seed':<6}{'train':<10}{'updates':<9}{'steps':<11}{'eval_sampled':<14}{'eval_mode':<10}")
    for s in seeds:
        for m in methods:
            d = run_dir(root, m, s)
            u, st = count_updates(d)
            ev = ["yes" if (d / f"eval_validation_{a}.json").exists() else "no" for a in ACTIONS]
            print(f"{m:<7}{s:<6}{run_state(d):<10}{u:<9}{st:<11}{ev[0]:<14}{ev[1]:<10}")
    sc = list((root / "scripted").glob("eval_validation_*.json")) if (root / "scripted").exists() else []
    print(f"scripted references: {len(sc)} result file(s)")
    print(f"compare output: {'yes' if (root / 'compare').exists() and any((root / 'compare').iterdir()) else 'no'}")


def check_config(root: Path, args) -> None:
    cfg = {"budget": args.budget, "missions": args.missions, "eval_limit": args.eval_limit}
    p = root / "queue_config.json"
    if p.exists():
        old = json.loads(p.read_text(encoding="utf-8"))
        if old != cfg:
            sys.exit(f"REFUSED: {p} has {old} but this call has {cfg}. "
                     "Do not mix smoke-test and full settings in one root; use a different --root.")
    else:
        p.write_text(json.dumps(cfg, indent=1), encoding="utf-8")


class Queue:
    def __init__(self, root: Path):
        self.root = root
        self.failures: list[str] = []

    def log(self, step, method, seed, status, minutes) -> None:
        row = {"step": step, "method": method, "seed": seed, "status": status,
               "minutes": round(minutes, 2), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        with (self.root / "queue_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def step(self, step, method, seed, cmd) -> None:
        print(f"\n=== {step} {method or ''} {'' if seed is None else 'seed' + str(seed)} ===\n$ {' '.join(cmd)}", flush=True)
        t0 = time.time()
        try:
            env = {**os.environ, "DRONE_EVAL_LEDGER": str(self.root / "eval_ledger.jsonl")}
            rc = subprocess.run([sys.executable, "-u", *cmd], env=env).returncode
        except Exception as e:  # noqa: BLE001
            print("could not launch:", e)
            rc = -1
        status = "ok" if rc == 0 else f"failed(rc={rc})"
        self.log(step, method, seed, status, (time.time() - t0) / 60)
        if rc != 0:
            self.failures.append(f"{step} {method or ''} {'' if seed is None else seed}".strip())
            print(f"!! {step} failed (rc={rc}); continuing with the next item", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--methods", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget", type=int)
    ap.add_argument("--missions", type=int)
    ap.add_argument("--eval-limit", type=int)
    ap.add_argument("--only", default="all", choices=["train", "eval", "scripted", "compare", "all"])
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args(argv)

    root = Path(args.root)
    if args.status:
        print_status(root, args.methods, args.seeds)
        return 0
    root.mkdir(parents=True, exist_ok=True)
    check_config(root, args)
    q = Queue(root)
    do = lambda s: args.only in ("all", s)  # noqa: E731
    limit = ["--limit", str(args.eval_limit)] if args.eval_limit else []

    if do("scripted"):
        out = root / "scripted"
        if list(out.glob("eval_validation_*.json")):
            print("scripted references already done, skipping")
        else:
            out.mkdir(parents=True, exist_ok=True)
            q.step("scripted", None, None, ["-m", "eval.scripted_eval", "--split", "validation", "--out", str(out), *limit])

    for s in args.seeds:            # round-robin: seed 0 of every method, then seed 1, ...
        for m in args.methods:
            d = run_dir(root, m, s)
            if do("train"):
                if (d / "done.json").exists():
                    print(f"[skip] train {m} seed{s}: done.json exists")
                else:
                    cmd = ["-m", "algos.train", "--config", CONFIGS[m], "--seed", str(s), "--out", str(d),
                           "--device", args.device, "--snapshot-every", "10"]
                    if args.budget:
                        cmd += ["--budget", str(args.budget)]
                    if args.missions:
                        cmd += ["--missions", str(args.missions)]
                    d.mkdir(parents=True, exist_ok=True)
                    q.step("train", m, s, cmd)
            if do("eval"):
                if not (d / "done.json").exists():
                    print(f"[skip] eval {m} seed{s}: training not finished")
                    continue
                for a in ACTIONS:
                    if (d / f"eval_validation_{a}.json").exists():
                        print(f"[skip] eval {m} seed{s} {a}: result exists")
                    else:
                        q.step(f"eval_{a}", m, s, ["-m", "eval.rl_eval", str(d), "--split", "validation",
                                                   "--actions", a, "--device", args.device, *limit])

    if do("compare"):
        out = root / "compare"
        out.mkdir(parents=True, exist_ok=True)
        q.step("compare", None, None, ["-m", "eval.compare", "--root", str(root), "--methods", *args.methods,
                                       "--seeds", *map(str, args.seeds), "--baseline", "b4", "--actions", "sampled",
                                       "--scripted", str(root / "scripted"), "--out", str(out)])

    if q.failures:
        print("\nFAILED STEPS:\n  " + "\n  ".join(q.failures))
        return 1
    print("\nqueue finished without failures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
