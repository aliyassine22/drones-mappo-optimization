"""Training on Modal. Uploads only the source packages and configs, never docs or data.

Benchmark (few updates):  modal run cloud/modal_app.py::bench --gpu-name L4
Training batch:           see `train_batch`, which refuses to run without an explicit cost cap.
Budget rules are in docs/COMPUTE.md.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("sim", "belief", "algos", "baselines", "eval", "configs")

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "numpy==1.26.3", "scipy", "torch==2.5.1", "pyyaml")
for name in PACKAGES:
    image = image.add_local_dir(str(ROOT / name), f"/root/project/{name}",
                                ignore=["**/__pycache__/**", "**/*.pyc"])

app = modal.App("drone-marl-training", image=image)
volume = modal.Volume.from_name("drone-marl-runs", create_if_missing=True)

# Dollars per second, from docs/COMPUTE.md.
GPU_PRICE = {"T4": 0.000164, "L4": 0.000222, "A10": 0.000306}
CPU_PRICE, MEM_PRICE = 0.0000131, 0.00000222
CORES, GIB = 4.0, 8


def price_per_second(gpu: str) -> float:
    return GPU_PRICE[gpu] + CORES * CPU_PRICE + GIB * MEM_PRICE


def _bench_body(updates: int) -> dict:
    import sys
    sys.path.insert(0, "/root/project")
    import torch
    from algos.mappo import Config, Trainer
    t = Trainer(Config(method="mappo", device="cuda", chunk=4096, budget=2_000_000))
    rows = []

    class Stop(Exception):
        pass

    def callback(trainer, row):
        rows.append(row)
        if len(rows) >= updates:
            raise Stop
    start = time.perf_counter()
    try:
        t.train(callback)
    except Stop:
        pass
    return {"gpu": torch.cuda.get_device_name(0), "wall": time.perf_counter() - start,
            "rollout_s": [round(r["t_rollout"], 2) for r in rows],
            "update_s": [round(r["t_update"], 2) for r in rows],
            "steps": [r["steps"] for r in rows],
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}


@app.function(gpu="T4", cpu=CORES, memory=GIB * 1024, timeout=600, retries=0)
def bench_t4(updates: int) -> dict:
    return _bench_body(updates)


@app.function(gpu="L4", cpu=CORES, memory=GIB * 1024, timeout=600, retries=0)
def bench_l4(updates: int) -> dict:
    return _bench_body(updates)


@app.local_entrypoint()
def bench(gpu_name: str = "L4", updates: int = 4):
    fn = {"T4": bench_t4, "L4": bench_l4}[gpu_name]
    start = time.time()
    result = fn.remote(updates)
    result["billed_estimate_usd"] = round((time.time() - start) * price_per_second(gpu_name), 4)
    per_update = sum(result["rollout_s"][1:] + result["update_s"][1:]) / max(1, len(result["steps"]) - 1)
    result["s_per_update"] = round(per_update, 2)
    print(json.dumps(result, indent=1))
