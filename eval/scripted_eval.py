"""Evaluate the scripted references B1-B3 on a seed split under all five radio conditions.

Usage: python -m eval.scripted_eval --split validation --out DIR [--policies NAME ...]
       [--limit N] [--batch N] [--difficulty standard|hard|private] [--drones N]
       [--i-know-this-reuses-test]
Writes DIR/eval_<split>_<policy>.json and .npz in the same format as eval.rl_eval, on the same
missions and radios (run_crossed), and appends to the evaluation ledger.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
from sim.constants import DIFFICULTIES
from pathlib import Path

import numpy as np

from baselines import cem_policies as cem
from baselines.scripted import Sweep, greedy
from eval import ledger
from eval.rl_eval import id_header, physics_for, write_results
from eval.run_matrix import run_crossed
from eval.splits import SPLITS, split_ids
from baselines.send_rules import RULES, WithSendRule
from sim.constants import DRONES
from sim.arena import check_size
from sim.team import check as check_drones

BASELINES = Path(__file__).resolve().parents[1] / "baselines"


class Greedy:
    """B2 as a policy object; `radio=True` is the radio-aware variant."""

    def __init__(self, n: int, radio: bool) -> None:
        self.radio = radio

    def __call__(self, env) -> np.ndarray:
        return greedy(env, self.radio)


class Random:
    """Uniform random actions, seeded per policy instance (optional floor reference)."""

    def __init__(self, n: int, seed: int = 0) -> None:
        self.n, self.rng = n, np.random.default_rng(seed)

    def __call__(self, env) -> np.ndarray:
        return self.rng.integers(0, 9, (self.n, env.drones))


# name: (factory, files whose content defines the policy)
POLICIES = {
    "b1_sweep": (Sweep, ["scripted.py"]),
    "b2_greedy": (lambda n: Greedy(n, False), ["scripted.py"]),
    "b2_radio_greedy": (lambda n: Greedy(n, True), ["scripted.py"]),
    "b3_transit": (cem.transit, ["cem_policies.py", "weights/transit-weights.npy"]),
    "b3_lookahead": (cem.lookahead, ["cem_policies.py", "weights/lookahead-search.npy"]),
    "b3_miss_likelihood": (cem.miss_likelihood, ["cem_policies.py", "weights/belief-update.npy",
                                                 "weights/transit-weights.npy"]),
    "random": (Random, []),
    # EXP-014: Lookahead extended to n drones and larger maps, weights re-tuned by CEM per rung
    # (experiments/cem_tune.py); files depend on the rung (policy_key). Not in any default list.
    "b3_lookahead_rt": (cem.RetunedLookahead, ["cem_policies.py"]),
}
RETUNED = ("b3_lookahead_rt",)
DEFAULT = [p for p in POLICIES if p not in ("random",) + RETUNED]
CEM_POLICIES = ("b3_transit", "b3_lookahead", "b3_miss_likelihood")   # 3 drones only
TEAM_DEFAULT = [p for p in DEFAULT if p not in CEM_POLICIES]          # any team size


def policy_key(name: str, drones: int = DRONES, size: int = 42) -> tuple:
    """(ledger key, {file: sha256}) of a policy: its name plus the code and weights it uses (for
    the re-tuned Lookahead: the weights of this team size and map)."""
    from eval.provenance import file_sha256
    names = list(POLICIES[name][1])
    if name in RETUNED:
        path = cem.retuned_weights_path(drones, size)
        if not path.exists():
            raise SystemExit(f"{name}: no re-tuned weights for {drones} drones / {size} m "
                             f"({path.name}); run experiments/cem_tune.py first")
        names.append(f"weights/{path.name}")
    files = {f: file_sha256(BASELINES / f) for f in names}
    text = name + "".join(f"|{f}:{h}" for f, h in sorted(files.items()))
    return hashlib.sha256(text.encode()).hexdigest(), files


def evaluate_policy(name: str, split: str, out, limit=None, batch: int = 100,
                    difficulty: str = "standard", reuse_test: bool = False,
                    drones: int = DRONES, size: int = 42, comm: str = "") -> dict:
    """Crossed evaluation of one scripted policy; writes eval_<split>_<name>.json/.npz.

    `drones` (scalable teams): team size. CEM-tuned policies (b3_*) exist only for 3 drones.
    `comm` (EXP-018): run with the send/silent action and this hand-written send rule.
    """
    from eval.provenance import write_manifest
    drones = check_drones(drones)
    if drones != DRONES and name in CEM_POLICIES:
        raise SystemExit(f"{name} is tuned for {DRONES} drones only; not evaluated with {drones}")
    size = check_size(size)
    if size != 42 and name in CEM_POLICIES:
        raise SystemExit(f"{name} is tuned for the 42 m map only; not evaluated at {size} m")
    if limit is not None and split in ledger.TEST_SPLITS:
        raise SystemExit(f"--limit is not allowed on {split}: test splits are evaluated whole")
    out = Path(out)
    ids = np.array(split_ids(split))[:limit]
    key, files = policy_key(name, drones, size)
    if comm:   # EXP-018: the same policy with a hand-written send/silent rule
        if comm not in RULES:
            raise SystemExit(f"unknown --comm {comm}")
        key = hashlib.sha256(f"{key}|comm:{comm}".encode()).hexdigest()
    header = {"kind": "scripted", "policy": name, "method": name, "policy_sha256": key, "comm": comm or None,
              "policy_files": files, **id_header(split, ids, limit),
              "actions": "seeded random" if name == "random" else "deterministic",
              "physics": physics_for(split), "difficulty": difficulty, "drones": drones,
              "size": size,
              "batch": batch,
              "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
                  timespec="seconds")}
    entry = ledger.begin(header, key=ledger.method_key(key, header), reuse_test=reuse_test)
    factory = POLICIES[name][0]
    make = (lambda n: WithSendRule(factory(n), n, comm)) if comm else factory
    results = run_crossed(ids, make, physics=header["physics"], batch=batch,
                          difficulty=difficulty, drones=drones, size=size, comm_action=bool(comm))
    stem = f"eval_{split}_{name}" + (f"_comm-{comm}" if comm else "")
    header["provenance"] = write_manifest(out, f"scripted_{stem[5:]}", {"device": "cpu"})
    doc = write_results(out, stem, results, header)
    ledger.finish(entry, {"output": str((out / f"{stem}.npz").resolve()),
                          "summary": doc["summary"]["all"]})
    return doc


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=[s for s in SPLITS if s != "train"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--policies", nargs="+", default=None, choices=list(POLICIES),
                        help="default: all references (B1-B3) for 3 drones; B1 and B2 otherwise")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--difficulty", default="standard", choices=list(DIFFICULTIES))
    parser.add_argument("--drones", type=int, default=DRONES)
    parser.add_argument("--size", type=int, default=42, help="map side in m (EXP-012)")
    parser.add_argument("--i-know-this-reuses-test", dest="reuse_test", action="store_true")
    parser.add_argument("--comm", default="", choices=["", *RULES],
                        help="EXP-018: run with the send/silent action and this hand-written rule")
    args = parser.parse_args(argv)
    policies = args.policies or (DEFAULT if args.drones == DRONES and args.size == 42
                                 else TEAM_DEFAULT)
    for name in policies:
        doc = evaluate_policy(name, args.split, args.out, args.limit, args.batch,
                              args.difficulty, args.reuse_test, args.drones, args.size, args.comm)
        row = doc["summary"]["all"]
        print(f"{name:20s} " + "  ".join(f"{k} {v:.3f}" for k, v in row.items()), flush=True)


if __name__ == "__main__":
    main()
