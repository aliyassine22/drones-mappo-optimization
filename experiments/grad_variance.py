"""Gradient-variance proxy (guide 8, G1 "Measure"): spread of the policy-gradient estimate.

For a trained run (its final.pt), K independent rollout batches are drawn at fixed weights. Each
batch gives advantages from that run's own reward and critic (normalised as in training, with
the survival weights for G1) and the policy-gradient estimate g_k = grad of the PPO surrogate at
ratio 1, i.e. -mean(w * A * log pi(a|o)), over the actor parameters. Reported:
  trace_cov  = sum over parameters of the variance of g_k across k
  mean_sq    = squared norm of the mean gradient
  noise_ratio = trace_cov / mean_sq  (lower = less noisy direction estimate)

Usage: python -m experiments.grad_variance RUN_DIR [RUN_DIR ...] --batches 8 --missions 64 --out FILE.json
Training missions only (train split). Descriptive; no claim is made on it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from algos.mappo import Config, Trainer
from sim.constants import DRONES


def batch_gradient(t: Trainer) -> torch.Tensor:
    r = t.collect()
    t.targets(r)
    alive = r.mask.flatten() > 0
    idx = alive.nonzero().squeeze(-1)
    adv = r.adv.flatten(0, 1)[idx]
    w = None
    if getattr(r, "weight", None) is not None:
        w = r.weight.flatten()[idx]
        w = w / w.mean()
        m = (w[:, None] * adv).sum() / (w.sum() * adv.shape[1])
        s = ((w[:, None] * (adv - m) ** 2).sum() / (w.sum() * adv.shape[1])).sqrt()
        adv = (adv - m) / (s + 1e-8)
    else:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    obs, act = r.obs.flatten(0, 1), r.actions.flatten(0, 1)[idx]
    t.actor.zero_grad()
    n = len(idx)
    for part in torch.arange(n, device=t.device).split(t.cfg.chunk):
        logits = t.actor(obs[idx[part]])
        logp = torch.distributions.Categorical(logits=logits).log_prob(act[part])
        a = adv[part] if w is None else w[part, None] * adv[part]
        (-(a * logp).sum() / (n * DRONES)).backward()
    return torch.cat([p.grad.flatten() for p in t.actor.parameters()]).detach().clone()


def measure(run_dir: Path, batches: int, missions: int, device: str, seed: int) -> dict:
    cfg_d = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    cfg_d.update(missions=missions, device=device, seed=seed)
    cfg_d["radios"] = tuple(cfg_d["radios"])
    t = Trainer(Config(**cfg_d))
    t.load(run_dir / "final.pt")
    t.rng = np.random.default_rng(np.random.SeedSequence([seed, 77]))   # same missions per seed
    torch.manual_seed(seed)
    g = torch.stack([batch_gradient(t) for _ in range(batches)])
    mean = g.mean(0)
    trace = float(g.var(0, unbiased=True).sum())
    msq = float((mean ** 2).sum())
    return {"run": str(run_dir), "batches": batches, "missions": missions,
            "trace_cov": trace, "mean_sq": msq, "noise_ratio": trace / msq if msq > 0 else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--missions", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = [measure(Path(r), a.batches, a.missions, a.device, a.seed) for r in a.runs]
    Path(a.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
