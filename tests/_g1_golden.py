"""Fingerprint of a short B4 training run on CPU (flag off). Used by the G1 regression test."""
import hashlib

import torch

from algos.mappo import Config, Trainer


def fingerprint(flags=None, **overrides) -> dict:
    """flags=None: B4 (golden from b3bd823). flags={"reward.expected_detection": True}: G1."""
    torch.set_num_threads(1)
    cfg = Config(method="mappo", device="cpu", missions=6, particles=128, budget=1000,
                 minibatches=2, epochs=2, lr=1e-3, chunk=256, flags=dict(flags or {}),
                 **overrides)
    t = Trainer(cfg)
    rows = t.train()
    h = hashlib.sha256()
    for module in (t.actor, t.critic):
        for k, v in sorted(module.state_dict().items()):
            h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    keys = ("update", "steps", "found", "crash", "time_s", "return", "kl", "clipfrac", "entropy",
            "v_loss", "explained_variance")
    return {"weights_sha256": h.hexdigest(), "updates": len(rows),
            "rows": [[repr(float(r[k])) for k in keys] for r in rows]}


if __name__ == "__main__":
    import json
    import sys
    if "--g1t" in sys.argv:
        print(json.dumps(fingerprint({"reward.expected_detection": True, "reward.time_aligned": True},
                                     gamma=1.0, time_cost=0.01), indent=1))
    else:
        flags = {"reward.expected_detection": True} if "--g1" in sys.argv else None
        print(json.dumps(fingerprint(flags), indent=1))
