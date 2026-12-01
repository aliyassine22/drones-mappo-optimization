"""Fingerprint of scripted outcomes and beliefs on standard and hard (EXP-007 regression).

Golden: tests/data/standard_hard_fingerprint_fff77cd.json, recorded with the code of commit
fff77cd (before the private-report variant). Usage: python -m tests._private_golden
"""
import hashlib

import numpy as np
import torch

from baselines import cem_policies as cem
from baselines.scripted import Sweep, greedy
from belief.particles import ParticleBelief
from eval.run_matrix import run_crossed
from eval.rl_eval import outcome_arrays
from sim.constants import RADIOS
from sim.env_core import VecSearch

IDS = np.arange(20_000_000, 20_000_020)
POLICIES = {"b1_sweep": Sweep, "b2_greedy": lambda n: (lambda env: greedy(env, False)),
            "b2_radio_greedy": lambda n: (lambda env: greedy(env, True)),
            "b3_transit": cem.transit, "b3_lookahead": cem.lookahead,
            "b3_miss_likelihood": cem.miss_likelihood}


def _hash(arrays: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays):
        h.update(k.encode())
        h.update(np.ascontiguousarray(arrays[k]).tobytes())
    return h.hexdigest()


def fingerprint() -> dict:
    torch.set_num_threads(1)
    out = {}
    for difficulty in ("standard", "hard"):
        for name, make in POLICIES.items():
            results = run_crossed(IDS, make, difficulty=difficulty, batch=len(IDS))
            out[f"{difficulty}/{name}"] = _hash(outcome_arrays(results))
        # Beliefs and observations along a radio-aware greedy rollout, all radio conditions.
        radios = [RADIOS[i % 5] for i in range(len(IDS))]
        env = VecSearch(IDS, radios, difficulty=difficulty)
        belief = ParticleBelief(env.report, env.estimated_drift, IDS, n=256,
                                difficulty=difficulty)
        h = hashlib.sha256()
        while env.active.any():
            obs, _, _, info = env.step(greedy(env, True))
            belief.update(info, env.t)
            h.update(belief.logw.numpy().tobytes())
            h.update(belief.x0.numpy().tobytes())
            h.update(_hash({k: v for k, v in obs.items() if k != "received"}).encode())
        out[f"{difficulty}/belief"] = h.hexdigest()
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(fingerprint(), indent=1))
