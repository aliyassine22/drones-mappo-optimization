"""Resumable, idempotent queue for EXP-001 (B4-B7 x seeds): train, evaluate, scripted references, compare.

Usage: python -m experiments.run_queue --root ROOT [--methods b4 b5 b6 b7] [--seeds 0 1 2 3 4]
       [--device cuda] [--only train|eval|scripted|compare|all] [--status]
--budget / --missions / --eval-limit exist for smoke tests only and are recorded in ROOT/queue_config.json;
mixing different values in one ROOT is refused.
The first call on a ROOT pins the git commit (queue_config.json "commit") and needs a clean tracked
tree; later calls from another commit, or with tracked modifications, are refused.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from eval.scripted_eval import DEFAULT as SCRIPTED

CONFIGS = {"b4": "configs/b4_mappo.yaml", "b5": "configs/b5_ippo.yaml",
           "b6": "configs/b6_shaping.yaml", "b7": "configs/b7_coma.yaml",
           "g1": "configs/g1_expected_detection.yaml",
           "g2_wi05": "configs/g2_individual_wi05.yaml", "g2_wi10": "configs/g2_individual_wi10.yaml",
           "b4_hard": "configs/b4_mappo_hard.yaml", "b5_hard": "configs/b5_ippo_hard.yaml",
           "b6_hard": "configs/b6_shaping_hard.yaml", "b7_hard": "configs/b7_coma_hard.yaml",
           "g1_hard": "configs/g1_expected_detection_hard.yaml",
           "g1t": "configs/g1t_time_aligned.yaml",
           "g1t_hard": "configs/g1t_time_aligned_hard.yaml",           # EXP-009
           "g1_gamma1": "configs/g1_gamma1.yaml",                      # EXP-010 arm A
           "g1t_gamma0995": "configs/g1t_gamma0995.yaml",              # EXP-010 arm B
           "g1t_priv": "configs/g1t_private.yaml",                     # EXP-017 parent arm
           "g3a_priv": "configs/g3a_private.yaml",                     # EXP-017 action only
           "g3_priv": "configs/g3_private.yaml",                       # EXP-017 G3
           "g1t_noid": "configs/g1t_noid.yaml",                         # EXP-011 (scalable teams)
           "g1t_sf": "configs/g1t_sf.yaml", "g1t_sf_x": "configs/g1t_sf_x.yaml",   # EXP-012
           "g1t_sf_ft": "configs/g1t_sf_ft.yaml", "g1t_sf_scratch": "configs/g1t_sf_scratch.yaml",
           "b4_sf": "configs/b4_sf.yaml"}                               # EXP-014
# EXP-017: runs with a send head are also evaluated with the always-send and never-send controls.
COMM_RUNS = ("g3a_priv", "g3_priv")
ACTIONS = ("sampled", "mode")
REPO = Path(__file__).resolve().parents[1]


def _git(*args) -> str:
    """Stdout of a git command in the repository, or exit with a clear message."""
    try:
        r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        sys.exit(f"REFUSED: cannot run git to check the code version: {e}")
    if r.returncode != 0:
        sys.exit(f"REFUSED: git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def current_commit() -> str:
    return _git("rev-parse", "HEAD")


def tracked_changes() -> str:
    """`git status --porcelain` of tracked files; empty when the working tree is clean."""
    return _git("status", "--porcelain", "--untracked-files=no")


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
    q = root / "queue_config.json"
    pinned = json.loads(q.read_text(encoding="utf-8")).get("commit") if q.exists() else None
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        head = ""
    note = "not pinned yet (set by the first run)" if not pinned else (
        "code is at this commit" if head == pinned else f"CODE IS AT {head or '?'}: check out the pinned commit")
    print(f"pinned commit: {pinned or '-'} ({note})")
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
    """Refuse mixed settings in one root, and pin (then enforce) the code commit of the root."""
    cfg = {"budget": args.budget, "missions": args.missions, "eval_limit": args.eval_limit}
    p = root / "queue_config.json"
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    if old is not None:
        saved = {k: old.get(k) for k in cfg}
        if saved != cfg:
            sys.exit(f"REFUSED: {p} has {saved} but this call has {cfg}. "
                     "Do not mix smoke-test and full settings in one root; use a different --root.")
    head, dirty = current_commit(), tracked_changes()
    pinned = (old or {}).get("commit")
    if pinned and head != pinned:
        sys.exit(f"REFUSED: {root} is pinned to commit {pinned} but the code is at {head}. "
                 f"Check out {pinned} (git checkout --detach {pinned}) or use a new --root.")
    if dirty:
        sys.exit(f"REFUSED: the working tree has tracked modifications, so the code is not commit "
                 f"{pinned or head}:\n{dirty}\nCommit or discard them (or use a clean checkout).")
    if not pinned:
        p.write_text(json.dumps({**cfg, "commit": head}, indent=1), encoding="utf-8")
        print(f"pinned {root} to commit {head}", flush=True)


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
        missing = [p for p in SCRIPTED if not (out / f"eval_validation_{p}.json").exists()]
        if not missing:
            print("scripted references already done, skipping")
        else:
            out.mkdir(parents=True, exist_ok=True)
            q.step("scripted", None, None, ["-m", "eval.scripted_eval", "--split", "validation",
                                            "--out", str(out), "--policies", *missing, *limit])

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
                if m in COMM_RUNS:
                    for rule in ("always", "never"):
                        if (d / f"eval_validation_sampled_{rule}.json").exists():
                            print(f"[skip] eval {m} seed{s} sampled {rule}: result exists")
                        else:
                            q.step(f"eval_sampled_{rule}", m, s,
                                   ["-m", "eval.rl_eval", str(d), "--split", "validation",
                                    "--actions", "sampled", "--comm", rule, "--device", args.device,
                                    *limit])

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
