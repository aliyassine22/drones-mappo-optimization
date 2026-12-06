# EXP-014: the fine-tuned policy against baselines built for each rung (vanilla MAPPO, re-tuned CEM)

- Date / author: 2026-12-06, implementation agent. **Pre-registration**, written before any CEM tuning, B4 training or EXP-014 evaluation. Timing (Gate B QA attempt 1): first written after EXP-012's Gate S result and after the F runs at 48 and 54 m had finished and been checked, and before any EXP-012 zero-shot (Z) evaluation or scripted reference at the rungs existed. The user had seen F's capped times at 48/54 m and a local preview of B1/B2/B2r there when requesting EXP-014. None of the EXP-014 baselines had been tuned, trained or evaluated. It becomes final when Gate B (this plan + its code) passes QA; later changes are recorded deviations. (EXP-013, G2 at 6 drones, stays deprioritised, D-026.)
- Branch `feat/scalable-teams`. User request (D-030, 2026-12-06): compare **only the fine-tuned variants** (EXP-012 arm F) against (1) vanilla MAPPO and (2) the CEM policy (the best non-learned method after ours), each built for 4 drones / 48 m, 5 / 54 m and 6 / 60 m; the CEM weights re-tuned by a CEM search at each rung (user: "Re-run the search").
- Not compared here: zero-shot (Z) and the source (S); their comparisons are EXP-012's.

## Question
At each rung, is the fine-tuned policy F (3-drone G1-T source, 3e5 fine-tune steps at the rung) faster to first detection than (a) vanilla MAPPO trained from scratch at that rung with the full 2e6-step budget, and (b) the B3 Lookahead policy extended to that rung and re-tuned there by CEM?

## Baselines
| label | what | built at each rung |
|---|---|---|
| `b4_sf` | **Vanilla MAPPO = B4**: sparse detection reward (+1 detection, −0.001 per step, −1 crash; γ = 0.995; base.yaml PPO settings), on the size-free networks (`actor.no_drone_id`, `critic.pooled`, `net.size_free`; the original B4 networks read only the 42 m grid with 3 drones). Trained **from scratch**, 2e6 joint steps (B4's budget rule: actual steps), `configs/b4_sf.yaml`, `--drones N --size L` | trained |
| `b3_lookahead_rt` | **B3 Lookahead** (the best CEM-tuned policy at 3 / 42 m, 14.01 s), extended to n drones and the larger map: the same waypoint rule, n report-centred sectors (boundaries report_x + 2w(k − (n−2)/2), k = 0…n−2; equal to left/middle/right for n = 3), the map's cells and edges. Its 11 weights **re-tuned by CEM at the rung** (`experiments/cem_tune.py`). **Sector boundary rule (fixed at Gate B QA attempt 1, before any tuning):** the n − 1 boundaries keep their spacing 2w but are shifted as a set into [3, L − 3] m, so that every sector holds at least one 3 m column of cells (2w ≥ 5 m within the CEM bounds); if the set is wider than L − 6 m, the boundaries are the equal-width sectors L·k/n (as Sweep and Greedy); a drone whose sector were still empty may choose any cell (unreachable with the shift; tested). n = 3 at 42 m keeps the original left/middle/right rule unchanged | tuned |

**CEM search (fixed before running):** start from the 3 / 42 m weights; spread and bounds of the old repository's `lookahead_search.py`; 8 generations × 24 candidates (candidate 0 = current mean) on the same 128 **training-split** missions per generation (radios uniform per mission); objective = mean capped time (s), lower is better; elite = best 6, new mean = elite mean, new spread = max(elite std, 0.55 × old); finalists = start mean + each generation's mean, chosen on 1000 fresh training missions; seed SeedSequence([872, n, L]). Validation and test missions are never used in tuning. CPU, run locally at the run commit; output `baselines/weights/lookahead-n<k>-s<L>.npy` + `.json` log (all candidates, scores, mission ids, commit), committed before the validation evaluation.

## Evaluation (fixed before any result)
Validation split, 1000 missions × 5 radios, as EXP-012: capped time (misses at H × 0.5 s of the rung), detection secondary; sampled actions primary for learned policies (F, B4), mode secondary. B4: `final.pt` of each seed, evaluated at its rung (checkpoint hash = `done.json`). CEM: `python -m eval.scripted_eval --split validation --policies b3_lookahead_rt --drones N --size L --out runs/exp012/n<k>_s<L>/scripted` (deterministic; header lists the rung's weight file). F: EXP-012's runs and evaluations.

Modal: B4 `modal run cloud/modal_runs.py --exp exp012 --rung-runs b4_sf --rungs 4@48,5@54,6@60 --seeds <seeds>`, at one commit for all B4 runs.

## Decision rules (pre-registered), per rung, computed by `python -m experiments.exp014_baselines --root runs/exp012 --rungs 4@48 5@54 6@60 --b4-seeds <seeds> --out results/exp014/baselines_sampled.md`
- **F vs B4:** Δ = F − B4, capped time, sampled, **two-level bootstrap** (seeds of each arm drawn independently, missions shared and paired; 10,000 resamples, seed 0). **F better** iff the 95% interval of Δ lies below 0 and ≥ 80% of F's seeds (4 of 4) have a mean below B4's mean over seeds (eval.compare's claim rule). **B4 better** iff the 95% interval of the same Δ lies above 0 and ≥ 80% of B4's seeds (4 of 4, or 2 of 2) have a mean below F's mean over seeds. Otherwise: no difference shown.
- **F vs CEM:** Δ = seed-mean F − CEM, **mission-level paired bootstrap** (10,000 resamples, seed 0). **F better** iff the interval lies below 0 and all 4 F seeds' means are below CEM's mean (EXP-012's H3 rule). **CEM better** iff the interval lies above 0 and all 4 F seeds are above. Otherwise: no difference shown.
- **Multiplicity:** 3 rungs × 2 baselines = 6 decisions, no correction; claims per rung; an overall statement ("F beats B4 / CEM") needs all three rungs.
- **What F − B4 does and does not show:** F and B4 differ in reward (G1-T vs B4), in pre-training (3-drone source vs none) and in budget (F: 2e6 at 3 / 42 m + 3e5 at the rung; B4: 2e6 at the rung). Budgets are counted differently: F's (G1-T) in survival-weighted steps (D-012; it simulates more mission steps than its budget), B4's in actual steps. B4 is not converged at 2e6 steps even at 3 / 42 m (EXP-005: 2.6 s better at 5e6), so F − B4 is a **fixed-budget** comparison of two complete methods, not an attribution to any one difference and not a comparison with a converged B4.
- **Few B4 seeds:** with 2 B4 seeds the seed level of the two-level bootstrap resamples from 2 values, so the interval understates seed variance; results with 2 seeds are reported with that caveat.
- **Check that tuning helped (descriptive):** the CEM search log reports the start (3 / 42 m) weights' and the chosen weights' capped time on the same 1000 training missions; the validation table reports the re-tuned CEM next to the best untuned heuristic at each rung.
- **Gate S caveat (EXP-012):** F's source failed Gate S (+0.34 s [−0.08, +0.77] against g1t_noid at 3 / 42 m); all F results carry that label.

**Descriptive:** detection, duplicate rate (against Sweep at the rung), per-radio capped time, the CEM search trace (training-mission scores per generation), B4 training curves.

## Budget
CEM tuning: CPU on the laptop, $0. B4: 3 rungs × seeds × about $0.7–1.3 per run (2e6 actual steps; per-update times from the EXP-012 pilots, B4 rollouts end at detection) plus evaluation; measured in Modal pilots (seed 900, 10 updates per rung) before Gate B closes. The seed count (2 or 4 per rung) is the user's decision after the pilot costs (D-024: about $14 left after EXP-012). With 2 B4 seeds, "≥ 80% of B4's seeds" means both.

## Order of work
1. Code (extended Lookahead, `RetunedLookahead`, `cem_tune`, `b4_sf`, `exp014_baselines`, tests); same-machine equivalence (the 3 / 42 m CEM paths must be unchanged); suite.
2. Gate B QA (this record + code).
3. B4 pilots (cost); user decides B4 seeds; CEM tuning (local); B4 runs (Modal); CEM evaluation; analysis; EXP-014 QA.

## Results / Interpretation / Decision / QA
(not yet run)
