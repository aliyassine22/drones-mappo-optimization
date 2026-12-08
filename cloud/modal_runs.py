"""Run training + validation evaluation of (method, seed) pairs on Modal, one container per run.

The container checks out COMMIT from a copy of the local .git (not the working tree), so the runs
use exactly the committed code. Library versions match the EXP-001 Colab manifests (Python 3.13,
numpy 2.4.6, scipy 1.16.3, torch 2.14.1, T4). Each run gets its own root on the volume, holding a
queue_config.json pinned to COMMIT, so experiments.run_queue enforces the commit and refuses mixed
settings. No two containers write the same file.

    modal run cloud/modal_runs.py --exp exp002 --runs g1:0,g1:1,g1:2,g1:3
    modal run cloud/modal_runs.py --exp exp002_pilot --runs g1:900 --stop-after 10 --no-eval
    modal run cloud/modal_runs.py --exp exp002 --status-only
    modal run cloud/modal_runs.py --exp exp011 --transfer g1t_noid:2,4,5,6   # scalable teams
    modal run cloud/modal_runs.py --exp exp012 --transfer g1t_sf:4@48,5@54,6@60   # EXP-012 zero-shot
    modal run cloud/modal_runs.py --exp exp012 --rung-runs g1t_sf_ft --rungs 4@48,5@54,6@60  # F
    modal volume get drone-marl-runs <exp> <local dir>

COMMIT must be committed locally (it need not be pushed). Cost rules: docs/COMPUTE.md.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REPO = "/root/repo"


def _git_dir() -> Path:
    """The repository's git directory. In a git worktree `.git` is a file, so use the common
    directory, which holds every commit (needed to check out a commit in the image)."""
    out = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout.strip()
    return (ROOT / out).resolve()


def _local_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


# DRONE_COMMIT overrides HEAD (e.g. to evaluate snapshots of runs made at an earlier commit).
import os as _os
COMMIT = (_os.environ.get("DRONE_COMMIT") or _local_commit()) if modal.is_local() else ""

image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git", "build-essential")
    .pip_install("numpy==2.4.6", "scipy==1.16.3", "torch==2.14.1", "gymnasium==1.4.0",
                 "pettingzoo==1.27.0", "pybullet==3.2.7", "PyYAML")
    .add_local_dir(str(_git_dir()) if modal.is_local() else "/nonexistent", f"{REPO}/.git", copy=True)
    .run_commands(
        f"cd {REPO} && git checkout -f {COMMIT} && git reset --hard {COMMIT}",
        f"cd {REPO} && test \"$(git rev-parse HEAD)\" = {COMMIT}",
        f"cd {REPO} && test -z \"$(git status --porcelain --untracked-files=no)\"",
        f"pip install -e {REPO} --no-deps",
    )
    .env({"DRONE_COMMIT": COMMIT})
)

app = modal.App("drone-marl-runs", image=image)
volume = modal.Volume.from_name("drone-marl-runs", create_if_missing=True)

CORES, GIB = 4.0, 8
# At most this many GPU containers at once per function (the workspace has a 10-GPU limit; an
# 8-run batch on 2026-12-04 triggered a usage email). Larger batches queue: same cost, longer wall time.
MAX_GPUS = 4
PRICE_PER_S = 0.000164 + CORES * 0.0000131 + GIB * 0.00000222   # T4, docs/COMPUTE.md


def _commit_loop(stop: threading.Event) -> None:
    while not stop.wait(120):
        try:
            volume.commit()
        except Exception as e:  # noqa: BLE001
            print("volume commit failed (will retry):", e, flush=True)


@app.function(gpu="T4", cpu=CORES, memory=GIB * 1024, max_containers=MAX_GPUS, timeout=4 * 3600,
              volumes={"/vol": volume}, retries=modal.Retries(max_retries=2, initial_delay=10.0))
def run_one(exp: str, method: str, seed: int, stop_after: int, do_eval: bool,
            budget: int = 0) -> dict:
    import os
    import torch
    commit = os.environ["DRONE_COMMIT"]
    root = Path("/vol") / exp / f"{method}_seed{seed}"
    root.mkdir(parents=True, exist_ok=True)
    qc = root / "queue_config.json"
    if not qc.exists():
        qc.write_text(json.dumps({"budget": budget or None, "missions": None, "eval_limit": None,
                                  "commit": commit}, indent=1), encoding="utf-8")
    stop = threading.Event()
    threading.Thread(target=_commit_loop, args=(stop,), daemon=True).start()
    t0 = time.time()
    rcs = {}
    try:
        if stop_after:
            # Pilot: train only, stop after a few updates (not part of any result).
            out = root / method / f"seed{seed}"
            import sys
            sys.path.insert(0, REPO)       # `experiments` is not part of the installed package
            from experiments.run_queue import CONFIGS
            cfg = CONFIGS[method]
            cmd = ["python", "-u", "-m", "algos.train", "--config", cfg, "--seed", str(seed),
                   "--out", str(out), "--device", "cuda", "--stop-after-updates", str(stop_after)]
            print("$", " ".join(cmd), flush=True)
            rcs["train"] = subprocess.run(cmd, cwd=REPO).returncode
        else:
            for only in ("train",) + (("eval",) if do_eval else ()):
                cmd = ["python", "-u", "-m", "experiments.run_queue", "--root", str(root),
                       "--methods", method, "--seeds", str(seed), "--device", "cuda", "--only", only]
                if budget:
                    cmd += ["--budget", str(budget)]
                print("$", " ".join(cmd), flush=True)
                rcs[only] = subprocess.run(cmd, cwd=REPO).returncode
    finally:
        stop.set()
        volume.commit()
    d = root / method / f"seed{seed}"
    return {"exp": exp, "method": method, "seed": seed, "commit": commit,
            "gpu": torch.cuda.get_device_name(0), "rc": rcs,
            "minutes": round((time.time() - t0) / 60, 1), "done": (d / "done.json").exists(),
            "evals": sorted(p.name for p in d.glob("eval_validation_*.json"))}


@app.function(gpu="T4", cpu=CORES, memory=GIB * 1024, max_containers=MAX_GPUS, timeout=3600, volumes={"/vol": volume})
def eval_snapshot(exp: str, method: str, seed: int, snapshot: str, out_exp: str) -> dict:
    """Validation evaluation (sampled) of a training snapshot, in a separate copy of the run
    directory so the final evaluation files are never overwritten. Exploratory analysis."""
    import os
    import shutil
    volume.reload()
    src = Path("/vol") / exp / f"{method}_seed{seed}" / method / f"seed{seed}"
    dst = Path("/vol") / out_exp / method / f"seed{seed}"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "manifest_train.json", "log.jsonl"):
        shutil.copyfile(src / name, dst / name)
    shutil.copyfile(src / "snapshots" / f"{snapshot}.pt", dst / f"{snapshot}.pt")
    env = {**os.environ, "DRONE_EVAL_LEDGER": str(dst / "eval_ledger.jsonl")}
    cmd = ["python", "-u", "-m", "eval.rl_eval", str(dst), "--split", "validation", "--actions",
           "sampled", "--checkpoint", str(dst / f"{snapshot}.pt"), "--device", "cuda"]
    print("$", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=REPO, env=env).returncode
    volume.commit()
    return {"method": method, "seed": seed, "snapshot": snapshot, "rc": rc,
            "commit": os.environ["DRONE_COMMIT"]}


@app.function(cpu=CORES, memory=GIB * 1024, timeout=4 * 3600, volumes={"/vol": volume},
              retries=modal.Retries(max_retries=1, initial_delay=10.0))
def scripted(exp: str, difficulty: str, drones: int = 3, size: int = 42) -> dict:
    """Scripted references on the validation split for one task variant (CPU only): B1-B3 for
    the original 3 drones on the 42 m map, B1 and B2 otherwise (CEM-tuned B3 is 3-drone, 42 m
    only)."""
    import os
    out = Path("/vol") / exp / "scripted"
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "DRONE_EVAL_LEDGER": str(out / "eval_ledger.jsonl")}
    cmd = ["python", "-u", "-m", "eval.scripted_eval", "--split", "validation", "--out", str(out),
           "--difficulty", difficulty, "--drones", str(drones), "--size", str(size)]
    print("$", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=REPO, env=env).returncode
    volume.commit()
    return {"scripted": difficulty, "drones": drones, "size": size, "rc": rc,
            "files": sorted(p.name for p in out.glob("*.npz"))}


@app.function(gpu="T4", cpu=CORES, memory=GIB * 1024, max_containers=MAX_GPUS, timeout=3600, volumes={"/vol": volume})
def eval_variant(src: str, method: str, seed: int, variant: str, out_exp: str) -> dict:
    """EXP-006: evaluate a finished run's final checkpoint in another environment variant
    (model mismatch), in a separate copy of the run directory."""
    import os
    import shutil
    volume.reload()
    s = Path("/vol") / src
    dst = Path("/vol") / out_exp / variant / method / f"seed{seed}"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "manifest_train.json", "log.jsonl", "final.pt"):
        shutil.copyfile(s / name, dst / name)
    env = {**os.environ, "DRONE_EVAL_LEDGER": str(dst / "eval_ledger.jsonl")}
    cmd = ["python", "-u", "-m", "eval.rl_eval", str(dst), "--split", "validation", "--actions",
           "sampled", "--device", "cuda", "--env-variant", variant]
    print("$", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=REPO, env=env).returncode
    volume.commit()
    return {"method": method, "seed": seed, "variant": variant, "rc": rc}


@app.function(gpu="T4", cpu=CORES, memory=GIB * 1024, max_containers=MAX_GPUS, timeout=3600, volumes={"/vol": volume})
def eval_comm(src_exp: str, method: str, seed: int, rule: str, out_exp: str) -> dict:
    """EXP-018: evaluate a finished EXP-017 run with a hand-written send rule (sampled actions),
    in a separate copy of the run directory."""
    import os
    import shutil
    volume.reload()
    s = Path("/vol") / src_exp / f"{method}_seed{seed}" / method / f"seed{seed}"
    dst = Path("/vol") / out_exp / method / f"seed{seed}"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "manifest_train.json", "log.jsonl", "final.pt"):
        shutil.copyfile(s / name, dst / name)
    env = {**os.environ, "DRONE_EVAL_LEDGER": str(dst / "eval_ledger.jsonl")}
    cmd = ["python", "-u", "-m", "eval.rl_eval", str(dst), "--split", "validation", "--actions",
           "sampled", "--device", "cuda", "--comm", rule]
    print("$", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=REPO, env=env).returncode
    volume.commit()
    return {"method": method, "seed": seed, "rule": rule, "rc": rc, "minutes": 0.0}


@app.function(cpu=CORES, memory=GIB * 1024, timeout=4 * 3600, volumes={"/vol": volume})
def scripted_comm(exp: str, rule: str) -> dict:
    """EXP-018: scripted references on the private variant with a hand-written send rule."""
    import os
    out = Path("/vol") / exp / "scripted"
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "DRONE_EVAL_LEDGER": str(out / f"eval_ledger_{rule}.jsonl")}
    cmd = ["python", "-u", "-m", "eval.scripted_eval", "--split", "validation", "--out", str(out),
           "--difficulty", "private", "--comm", rule, "--policies", "b2_radio_greedy", "b3_transit",
           "b3_lookahead", "b3_miss_likelihood"]
    print("$", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=REPO, env=env).returncode
    volume.commit()
    return {"scripted_comm": rule, "rc": rc, "files": sorted(p.name for p in out.glob(f"*comm-{rule}.npz"))}
@app.function(gpu="T4", cpu=CORES, memory=GIB * 1024, max_containers=MAX_GPUS, timeout=3600,
              volumes={"/vol": volume})
def eval_transfer(exp: str, method: str, seed: int, drones: int, size: int = 42) -> dict:
    """Scalable teams (EXP-011): evaluate a finished run's final checkpoint with another team size,
    in a separate copy of the run directory (<exp>/n<drones>/<method>/seed<k>), sampled and mode
    actions. The training run itself is never modified."""
    import os
    import shutil
    volume.reload()
    src = Path("/vol") / exp / f"{method}_seed{seed}" / method / f"seed{seed}"
    dst = Path("/vol") / exp / rung_dir(drones, size) / method / f"seed{seed}"
    dst.mkdir(parents=True, exist_ok=True)
    # done.json travels with final.pt so experiments/exp011_transfer.py can check the hash.
    for name in ("config.json", "manifest_train.json", "log.jsonl", "final.pt", "done.json"):
        shutil.copyfile(src / name, dst / name)
    env = {**os.environ, "DRONE_EVAL_LEDGER": str(dst / "eval_ledger.jsonl")}
    rcs = {}
    for actions in ("sampled", "mode"):
        if (dst / f"eval_validation_{actions}.json").exists():
            rcs[actions] = "exists"
            continue
        cmd = ["python", "-u", "-m", "eval.rl_eval", str(dst), "--split", "validation", "--actions",
               actions, "--device", "cuda", "--drones", str(drones), "--size", str(size)]
        print("$", " ".join(cmd), flush=True)
        rcs[actions] = subprocess.run(cmd, cwd=REPO, env=env).returncode
    volume.commit()
    return {"method": method, "seed": seed, "drones": drones, "size": size, "rc": rcs,
            "commit": os.environ["DRONE_COMMIT"]}


def rung_dir(drones: int, size: int) -> str:
    """Directory of one (team size, map size) pair: n<k> on the 42 m map (EXP-011 layout),
    n<k>_s<L> otherwise (EXP-012)."""
    return f"n{drones}" if size == 42 else f"n{drones}_s{size}"


@app.function(gpu="T4", cpu=CORES, memory=GIB * 1024, max_containers=MAX_GPUS, timeout=6 * 3600,
              volumes={"/vol": volume}, retries=modal.Retries(max_retries=2, initial_delay=10.0))
def run_rung(exp: str, method: str, seed: int, drones: int, size: int, stop_after: int = 0) -> dict:
    """EXP-012/EXP-014: train <method> (g1t_sf_ft, g1t_sf_scratch, g1t_sf_x or b4_sf) at one rung into
    <exp>/n<k>_s<L>/<method>/seed<s>, then evaluate final.pt there (sampled and mode). The
    fine-tune starts from the source run <exp>/g1t_sf_seed<s>/g1t_sf/seed<s>/final.pt, whose
    sha256 is stored in the run's config.json. Resumes from checkpoint.pt after a preemption."""
    import os
    import sys
    import torch
    sys.path.insert(0, REPO)               # `experiments` is not part of the installed package
    from experiments.run_queue import CONFIGS
    volume.reload()
    commit = os.environ["DRONE_COMMIT"]
    out = Path("/vol") / exp / rung_dir(drones, size) / method / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=_commit_loop, args=(stop,), daemon=True).start()
    t0, rcs = time.time(), {}
    try:
        cmd = ["python", "-u", "-m", "algos.train", "--config", CONFIGS[method], "--seed",
               str(seed), "--out", str(out), "--device", "cuda", "--drones", str(drones),
               "--size", str(size)]
        if method == "g1t_sf_ft":
            src = Path("/vol") / exp / f"g1t_sf_seed{seed}" / "g1t_sf" / f"seed{seed}"
            if not (src / "done.json").exists():
                raise RuntimeError(f"source run {src} is not finished")
            cmd += ["--init-from", str(src / "final.pt")]
        if stop_after:
            cmd += ["--stop-after-updates", str(stop_after)]
        print("$", " ".join(cmd), flush=True)
        rcs["train"] = subprocess.run(cmd, cwd=REPO).returncode
        if not stop_after and (out / "done.json").exists():
            env = {**os.environ, "DRONE_EVAL_LEDGER": str(out / "eval_ledger.jsonl")}
            for actions in ("sampled", "mode"):
                if (out / f"eval_validation_{actions}.json").exists():
                    rcs[actions] = "exists"
                    continue
                cmd = ["python", "-u", "-m", "eval.rl_eval", str(out), "--split", "validation",
                       "--actions", actions, "--device", "cuda"]
                print("$", " ".join(cmd), flush=True)
                rcs[actions] = subprocess.run(cmd, cwd=REPO, env=env).returncode
    finally:
        stop.set()
        volume.commit()
    return {"exp": exp, "method": method, "seed": seed, "drones": drones, "size": size,
            "commit": commit, "gpu": torch.cuda.get_device_name(0), "rc": rcs,
            "minutes": round((time.time() - t0) / 60, 1), "done": (out / "done.json").exists()}


@app.function(volumes={"/vol": volume}, timeout=300)
def status(exp: str) -> str:
    volume.reload()
    out = []
    for d in sorted((Path("/vol") / exp).glob("*/*/seed*")):
        last = None
        if (d / "log.jsonl").exists():
            lines = [x for x in (d / "log.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            last = json.loads(lines[-1]) if lines else None
        out.append(f"{d.relative_to(Path('/vol') / exp)}: update {last['update'] if last else 0}, "
                   f"steps {round(last['steps']) if last else 0}, done {(d / 'done.json').exists()}, "
                   f"evals {sorted(p.name for p in d.glob('eval_validation_*.json'))}")
    return "\n".join(out) or "nothing yet"


@app.local_entrypoint()
def main(exp: str, runs: str = "", stop_after: int = 0, no_eval: bool = False,
         status_only: bool = False, snapshot: str = "", out_exp: str = "", budget: int = 0,
         scripted_difficulty: str = "", mismatch: bool = False, comm_baselines: bool = False,
         transfer: str = "", seeds: str = "0,1,2,3", rung_runs: str = "", rungs: str = ""):
    if status_only:
        print(status.remote(exp))
        return
    if comm_baselines:
        # EXP-018: hand-written send rules on the private variant (evaluation only, one app).
        # "exp012" is the Modal volume directory of the EXP-017 (G3) runs.
        start = time.time()
        scs = [scripted_comm.spawn(exp, rule) for rule in ("on_new", "never")]
        jobs = [("exp012", m, sd, "on_new", exp) for m in ("g1t_priv", "g3_priv") for sd in range(4)]
        print(f"commit {COMMIT}; comm baselines -> {exp}: {len(jobs)} RL evals + scripted x2")
        for r in eval_comm.starmap(jobs):
            print(json.dumps(r))
        for sc in scs:
            print(json.dumps(sc.get()))
        print(f"wall {(time.time() - start) / 60:.1f} min")
        return

    def parse_rungs(text):
        """"4,5" (42 m map) or "4@48,5@54" -> [(drones, size), ...]."""
        out = []
        for x in (x for x in text.split(",") if x):
            n, _, size = x.partition("@")
            out.append((int(n), int(size or 42)))
        return out

    if rung_runs:
        # EXP-012: train and evaluate <method> at each rung, seeds `seeds`.
        seed_list = [int(k) for k in seeds.split(",") if k]
        jobs = [(exp, rung_runs, k, n, size, stop_after)
                for n, size in parse_rungs(rungs) for k in seed_list]
        print(f"commit {COMMIT}; rung runs {rung_runs} seeds {seed_list} at {parse_rungs(rungs)} "
              f"({len(jobs)} runs); stop_after {stop_after}")
        start = time.time()
        results = list(run_rung.starmap(jobs))
        for r in results:
            print(json.dumps(r))
        billed = sum(r["minutes"] for r in results) * 60
        print(f"wall {(time.time() - start) / 60:.1f} min; estimated cost about "
              f"${billed * PRICE_PER_S:.2f} (container minutes x T4 rate, excludes image build)")
        return
    if transfer:
        # Scalable teams: "<method>:<n>,<n>,..." (or "<n>@<size>,...", EXP-012) evaluates
        # <exp>/<method>_seed<k> at each rung, plus the scripted references (B1, B2) at each
        # rung in <exp>/<rung dir>/scripted.
        method, sizes = transfer.split(":")
        sizes = parse_rungs(sizes)
        seed_list = [int(k) for k in seeds.split(",") if k]
        jobs = [(exp, method, k, n, size) for n, size in sizes for k in seed_list]
        print(f"commit {COMMIT}; transfer {method} seeds {seed_list} -> rungs {sizes} ({len(jobs)} evals)")
        start = time.time()
        scs = [scripted.spawn(f"{exp}/{rung_dir(n, size)}", "standard", n, size)
               for n, size in sizes]
        results = list(eval_transfer.starmap(jobs))
        for r in results:
            print(json.dumps(r))
        for sc in scs:
            print(json.dumps(sc.get()))
        print(f"wall {(time.time() - start) / 60:.1f} min")
        return
    if mismatch:
        from sim.constants import MISMATCH
        srcs = [("exp002/g1_seed%d/g1/seed%d" % (s, s), "g1", s) for s in range(4)]
        srcs.append(("exp005_b4_5e6/b4_seed0/b4/seed0", "b4_5e6", 0))
        jobs = [(src, m, s, v, exp) for v in MISMATCH for src, m, s in srcs]
        print(f"commit {COMMIT}; mismatch evals {len(jobs)} + scripted x{len(MISMATCH)} -> {exp}")
        scs = [scripted.spawn(f"{exp}/{v}", v) for v in MISMATCH]
        for r in eval_variant.starmap(jobs):
            print(json.dumps(r))
        for sc in scs:
            print(json.dumps(sc.get()))
        return
    if snapshot:
        pairs = [(m, int(s)) for m, s in (x.split(":") for x in runs.split(",") if x)]
        print(f"commit {COMMIT}; snapshot {snapshot} of {pairs} from {exp} -> {out_exp}")
        for r in eval_snapshot.starmap([(exp, m, s, snapshot, out_exp) for m, s in pairs]):
            print(json.dumps(r))
        return
    pairs = [(m, int(s)) for m, s in (x.split(":") for x in runs.split(",") if x)]
    print(f"commit {COMMIT}; exp {exp}; runs {pairs}; stop_after {stop_after}; eval {not no_eval}; "
          f"budget {budget or 'default'}; scripted {scripted_difficulty or '-'}")
    start = time.time()
    sc = scripted.spawn(exp, scripted_difficulty) if scripted_difficulty else None
    results = list(run_one.starmap([(exp, m, s, stop_after, not no_eval, budget) for m, s in pairs]))
    if sc is not None:
        results.append({**sc.get(), "minutes": 0.0})
    for r in results:
        print(json.dumps(r))
    billed = sum(r["minutes"] for r in results) * 60
    print(f"wall {(time.time() - start) / 60:.1f} min; estimated cost about ${billed * PRICE_PER_S:.2f} "
          "(container minutes x T4 rate, excludes image build)")
