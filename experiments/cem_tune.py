"""EXP-014: re-tune B3 Lookahead's 11 weights by the cross-entropy method (CEM) at one rung.

Usage: python -m experiments.cem_tune --drones 6 --size 60 [--out baselines/weights]

The policy is the hand-written Lookahead rule (baselines.cem_policies.PathSearch, extended to n
drones and larger maps); CEM only searches its 11 numbers. Procedure (pre-registered in
experiments/EXP-014-rung-baselines.md, after the old repository's lookahead_search.py):
- start: mean = the 3-drone, 42 m weights (baselines/weights/lookahead-search.npy), spread and
  bounds as in the old repository;
- 8 generations x 24 candidates (candidate 0 = the current mean), each evaluated on the same 128
  missions of the **training split** (common random numbers), radios drawn uniformly per mission;
- objective: mean capped time to first detection (s), lower is better (the project's metric);
- elite = best 6; new mean = elite mean; new spread = max(elite std, 0.55 x old spread);
- finalists = the start mean and the mean after each generation, scored on 1000 fresh training
  missions; the best finalist is saved as baselines/weights/lookahead-n<k>-s<L>.npy, with a JSON
  log (all candidates, scores, mission ids, commit).
Validation and test missions are never used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from baselines.cem_policies import WEIGHTS, PathSearch, retuned_weights_path
from eval.run_matrix import run
from eval.splits import assert_train_ids, sample_train_ids
from sim.arena import check_size
from sim.constants import RADIOS
from sim.team import check as check_drones

GENERATIONS, POPULATION, MISSIONS, ELITE, SELECTION = 8, 24, 128, 6, 1000
SPREAD = np.array([1, .35, .4, .05, .7, 15, .15, .65, .35, .25, .2])
LOW = np.array([4, 1, .5, .025, 2.5, 30, .05, 2, .1, .1, .02])
HIGH = np.array([14, 5, 5, .43, 8, 200, 1, 8, 2, 1.5, 1.4])
SEED = 872                       # the old repository's CEM seed


class _Fixed(PathSearch):
    """PathSearch with per-mission weights at any size (the tuner's evaluation policy)."""
    any_size = True


def score(weights: np.ndarray, ids, radios, drones: int, size: int) -> np.ndarray:
    """Mean capped time (s) of each weight vector over the missions (same missions for all)."""
    k = len(weights)
    tiled_ids = np.tile(ids, k)
    tiled_radios = list(radios) * k
    per = np.repeat(weights, len(ids), axis=0)
    out = run(tiled_ids, tiled_radios, lambda n: _Fixed(n, per), drones=drones, size=size)
    return out.capped_seconds.reshape(k, len(ids)).mean(1)


def tune(drones: int, size: int, generations=GENERATIONS, population=POPULATION,
         missions=MISSIONS, elite=ELITE, selection=SELECTION, seed=SEED) -> dict:
    rng = np.random.default_rng(np.random.SeedSequence([seed, drones, size]))
    mean = np.load(WEIGHTS / "lookahead-search.npy").astype(float)
    spread = SPREAD.copy()
    log = {"drones": drones, "size": size, "start": mean.tolist(), "generations": []}
    finalists = [mean.copy()]
    for g in range(generations):
        cohort = np.clip(rng.normal(mean, spread, (population, len(mean))), LOW, HIGH)
        cohort[0] = mean
        ids = sample_train_ids(rng, missions)
        assert_train_ids(ids)
        radios = [RADIOS[i] for i in rng.integers(0, len(RADIOS), missions)]
        s = score(cohort, ids, radios, drones, size)
        best = cohort[np.argsort(s)[:elite]]
        mean = best.mean(0)
        spread = np.maximum(best.std(0), spread * 0.55)
        finalists.append(mean.copy())
        log["generations"].append({"ids": [int(i) for i in ids], "radios": radios,
                                   "cohort": cohort.tolist(), "capped_s": s.tolist(),
                                   "mean": mean.tolist(), "spread": spread.tolist()})
        print(f"generation {g + 1}: best {s.min():.2f} s, cohort median {np.median(s):.2f} s",
              flush=True)
    ids = sample_train_ids(rng, selection)
    assert_train_ids(ids)
    radios = [RADIOS[i] for i in rng.integers(0, len(RADIOS), selection)]
    final = np.array([score(f[None], ids, radios, drones, size)[0] for f in finalists])
    chosen = int(np.argmin(final))
    log.update({"selection_ids": [int(i) for i in ids], "selection_radios": radios,
                "finalists": [f.tolist() for f in finalists], "finalist_capped_s": final.tolist(),
                "chosen": chosen, "weights": finalists[chosen].tolist()})
    print(f"finalists (capped s on {selection} training missions): "
          + ", ".join(f"{x:.2f}" for x in final) + f"; chosen {chosen}", flush=True)
    return log


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drones", type=int, required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--out", default=str(WEIGHTS))
    args = ap.parse_args(argv)
    drones, size = check_drones(args.drones), check_size(args.size)
    if (drones, size) == (3, 42):
        raise SystemExit("3 drones / 42 m already has its CEM weights (lookahead-search.npy)")
    from eval.provenance import git_state
    log = tune(drones, size)
    log["provenance"] = git_state()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / retuned_weights_path(drones, size).name
    np.save(path, np.asarray(log["weights"]))
    path.with_suffix(".json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
