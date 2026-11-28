"""Finish EXP-001 on Modal: the runs Colab did not complete (B6 seed 4 restarted from scratch, B7 seed 4).

Code: the container checks out the pinned EXP-001 commit from a copy of the local .git (not the working
tree), so every run uses exactly the code of the 18 Colab runs. Library versions match the Colab
manifests (Python 3.13, numpy 2.4.6, scipy 1.16.3, torch 2.14.1, T4 GPU).

Each (method, seed) runs in its own container and its own root on the volume, so no two containers
write the same file. Each root holds a copy of the Colab queue_config.json, so run_queue enforces the
same commit and the same full settings (no smoke-test budget).

    modal run cloud/modal_exp001.py                 # both runs in parallel, then evaluation
    modal run cloud/modal_exp001.py --status-only   # progress from the volume
    modal volume get drone-marl-runs exp001_modal <local dir>

Cost rules: docs/COMPUTE.md.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "b3bd823b34054321ca622371f9248bc6cd37bf5a"
QUEUE_CONFIG = {"budget": None, "missions": None, "eval_limit": None, "commit": COMMIT}
RUNS = [("b6", 4), ("b7", 4)]
VOL_ROOT = "/vol/exp001_modal"
REPO = "/root/repo"

image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git", "build-essential")
    .pip_install("numpy==2.4.6", "scipy==1.16.3", "torch==2.14.1", "gymnasium==1.4.0",
                 "pettingzoo==1.27.0", "pybullet==3.2.7", "PyYAML")
    .add_local_dir(str(ROOT / ".git"), f"{REPO}/.git", copy=True)
    .run_commands(
        f"cd {REPO} && git checkout -f {COMMIT} && git reset --hard {COMMIT}",
        f"cd {REPO} && test \"$(git rev-parse HEAD)\" = {COMMIT}",
        f"cd {REPO} && test -z \"$(git status --porcelain --untracked-files=no)\"",
        f"pip install -e {REPO} --no-deps",
    )
)

app = modal.App("drone-marl-exp001", image=image)
volume = modal.Volume.from_name("drone-marl-runs", create_if_missing=True)

CORES, GIB = 4.0, 8
PRICE_PER_S = 0.000164 + CORES * 0.0000131 + GIB * 0.00000222   # T4, docs/COMPUTE.md


def _commit_loop(stop: threading.Event) -> None:
    while not stop.wait(120):
        try:
            volume.commit()
        except Exception as e:  # noqa: BLE001
            print("volume commit failed (will retry):", e, flush=True)


def _queue(root: str, method: str, seed: int, only: str) -> int:
    cmd = ["python", "-u", "-m", "experiments.run_queue", "--root", root, "--methods", method,
           "--seeds", str(seed), "--device", "cuda", "--only", only]
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=REPO).returncode


@app.function(gpu="T4", cpu=CORES, memory=GIB * 1024, timeout=3 * 3600,
              volumes={"/vol": volume}, retries=modal.Retries(max_retries=2, initial_delay=10.0))
def run_one(method: str, seed: int) -> dict:
    import torch
    root = Path(VOL_ROOT) / f"{method}_seed{seed}"
    root.mkdir(parents=True, exist_ok=True)
    qc = root / "queue_config.json"
    if not qc.exists():
        qc.write_text(json.dumps(QUEUE_CONFIG, indent=1), encoding="utf-8")
    stop = threading.Event()
    threading.Thread(target=_commit_loop, args=(stop,), daemon=True).start()
    t0 = time.time()
    try:
        rc_train = _queue(str(root), method, seed, "train")
        rc_eval = _queue(str(root), method, seed, "eval")
    finally:
        stop.set()
        volume.commit()
    d = root / method / f"seed{seed}"
    return {"method": method, "seed": seed, "gpu": torch.cuda.get_device_name(0),
            "rc_train": rc_train, "rc_eval": rc_eval, "minutes": round((time.time() - t0) / 60, 1),
            "done": (d / "done.json").exists(),
            "evals": sorted(p.name for p in d.glob("eval_validation_*.json"))}


@app.function(volumes={"/vol": volume}, timeout=300)
def status() -> str:
    volume.reload()
    out = []
    for m, s in RUNS:
        d = Path(VOL_ROOT) / f"{m}_seed{s}" / m / f"seed{s}"
        last = None
        if (d / "log.jsonl").exists():
            lines = [l for l in (d / "log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            last = json.loads(lines[-1]) if lines else None
        out.append(f"{m} seed{s}: update {last['update'] if last else 0}, steps {last['steps'] if last else 0}, "
                   f"done {(d / 'done.json').exists()}, evals {sorted(p.name for p in d.glob('eval_validation_*.json'))}")
    return "\n".join(out)


@app.local_entrypoint()
def main(status_only: bool = False):
    if status_only:
        print(status.remote())
        return
    start = time.time()
    results = list(run_one.starmap(RUNS))
    wall = time.time() - start
    for r in results:
        print(json.dumps(r))
    billed = sum(r["minutes"] for r in results) * 60
    print(f"wall {wall / 60:.1f} min; estimated cost about ${billed * PRICE_PER_S:.2f} "
          f"(container minutes x T4 rate, excludes image build)")
