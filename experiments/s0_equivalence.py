"""Gate S0 (scalable teams): same-machine equivalence of the original 3-drone code paths.

The stored golden fingerprints (tests/data) depend on the CPU's floating-point kernels and do
not reproduce on every machine. This script prints fingerprints of every earlier code path so
that the code before and after a change can be compared **on the same machine**:

    cd <checkout of the base commit>   && python <this file> --out base.json
    cd <checkout of the changed code>  && python <this file> --out head.json
    python <this file> --compare base.json head.json

It imports the code of the current working directory (not of this file's checkout) and uses
only APIs that existed before the scalable-teams change. Covered: short CPU training runs of
B4, B5, B6, B7, G1, G1-T, G2 (standard), B4 and G1 (hard), B4 (private); scripted references
B1, B2, B2r, B3 x3 and random on standard, hard, private and two mismatch variants; one actor
evaluation with sampled actions. Not a result: equality checks only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.getcwd())

TRAIN = {
    "b4": dict(method="mappo"), "b5": dict(method="ippo"), "b6": dict(method="shaping"),
    "b7": dict(method="coma"),
    "g1": dict(flags={"reward.expected_detection": True}),
    "g1t": dict(gamma=1.0, time_cost=0.01,
                flags={"reward.expected_detection": True, "reward.time_aligned": True}),
    "g2": dict(credit_w_individual=0.5,
               flags={"reward.expected_detection": True, "credit.individual": True}),
    "b4_hard": dict(difficulty="hard"),
    "g1_hard": dict(difficulty="hard", flags={"reward.expected_detection": True}),
    "b4_private": dict(difficulty="private"),
}
SCRIPTED_VARIANTS = ("standard", "hard", "private", "mm_pd60", "mm_drift2")


def _hash_arrays(*arrays) -> str:
    import numpy as np
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def train_fingerprint(spec: dict) -> dict:
    import torch
    from algos.mappo import Config, Trainer
    torch.set_num_threads(1)
    spec = dict(spec)
    flags = spec.pop("flags", {})
    cfg = Config(device="cpu", missions=6, particles=128, budget=1000, minibatches=2, epochs=2,
                 lr=1e-3, chunk=256, flags=flags, **spec)
    t = Trainer(cfg)
    rows = t.train()
    h = hashlib.sha256()
    for module in (t.actor, t.critic):
        for k, v in sorted(module.state_dict().items()):
            h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return {"weights_sha256": h.hexdigest(),
            "rows": [{k: repr(v) for k, v in sorted(r.items()) if not k.startswith("t_")}
                     for r in rows]}


def outcome_hash(results: dict) -> str:
    parts = []
    for radio in sorted(results):
        o = results[radio]
        parts += [o.ids, o.found, o.crashed, o.time, o.returns, o.duplicate, o.searches,
                  o.coverage, o.sent, o.received, o.duplicate_scans]
    return _hash_arrays(*parts)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args(argv)
    if args.compare:
        a, b = (json.load(open(p, encoding="utf-8")) for p in args.compare)
        bad = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        print(f"{len(set(a) | set(b)) - len(bad)} identical, {len(bad)} different"
              + (": " + ", ".join(bad) if bad else ""))
        sys.exit(1 if bad else 0)
    import torch
    from algos.critics import Actor
    from algos.mappo import ActorPolicy
    from eval.run_matrix import run_crossed
    from eval.scripted_eval import POLICIES
    from eval.splits import split_ids
    out = {}
    for name, spec in TRAIN.items():
        out[f"train/{name}"] = train_fingerprint(spec)
        print("train", name, out[f"train/{name}"]["weights_sha256"][:12], flush=True)
    ids = split_ids("validation")[:20]
    for variant in SCRIPTED_VARIANTS:
        for policy, (factory, _) in POLICIES.items():
            if policy == "b3_lookahead_rt":    # EXP-014 policy, not an earlier code path (no 3/42 weights)
                continue
            out[f"scripted/{variant}/{policy}"] = outcome_hash(
                run_crossed(ids, factory, batch=10, difficulty=variant))
        print("scripted", variant, flush=True)
    torch.manual_seed(1234)
    actor = Actor().eval()
    out["actor_eval/sampled"] = outcome_hash(run_crossed(
        ids[:10], lambda n: ActorPolicy(actor, n, particles=256, greedy=False), batch=10))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, sort_keys=True)
    print(f"{len(out)} fingerprints", flush=True)


if __name__ == "__main__":
    main()
