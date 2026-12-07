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

## Run record
- **Seeds (user, D-031):** B4 seeds 0–3 at every rung, after the pilots (seed 900, 10 updates per rung, about $0.19).
- **CEM tuning:** local CPU at 44f8a11 (Gate B closed). Weights and logs committed in 7b3cd9c before any validation evaluation of `b3_lookahead_rt` at the rungs. The 60 m log records commit 07e5a6e, a docs-only commit (D-031) after 44f8a11; no code differs. Validation evaluation (`eval.scripted_eval --policies b3_lookahead_rt`) at 7b3cd9c, full split, the rung's weight file listed in each header.
- **B4:** Modal T4, `modal run --detach cloud/modal_runs.py --exp exp012 --rung-runs b4_sf --rungs 4@48,5@54,6@60 --seeds 0,1,2,3`, `DRONE_COMMIT` = 44f8a11 for all 12 runs (recorded in the launcher output and in every B4 evaluation header's provenance); every run reports train / sampled / mode exit code 0. 2.00–2.01e6 actual steps (166–200 updates). 154 min wall, about $8.47 (runner estimate).
- **Input checks passed** (`exp014_baselines`): B4 config equal to `configs/b4_sf.yaml` at the rung, seed, checkpoint sha = `done.json`, full validation split, same missions and radios as F; CEM header lists `weights/lookahead-n<k>-s<L>.npy`. File hashes: `results/exp014/raw_files_sha256.txt`.

## Results
Validation, 1000 missions × 5 radios, capped time (s). `results/exp014/baselines_{sampled,mode}.md` (+ `.json`). F's numbers are EXP-012's.

**Sampled actions (primary):**

| rung | F (seed SD) | B4 (seed SD) | re-tuned CEM | best untuned heuristic | F − B4 [95%, two-level] | F better / B4 better | F − CEM [95%, missions] | F seeds < CEM | F better / CEM better |
|---|---|---|---|---|---|---|---|---|---|
| 4 / 48 m | 12.60 (0.08) | 15.74 (0.10) | 13.44 | 21.92 (B2r) | −3.14 [−3.62, −2.65] | **yes** / no | −0.84 [−1.45, −0.24] | 4 / 4 | **yes** / no |
| 5 / 54 m | 12.47 (0.19) | 16.53 (0.32) | 12.90 | 22.69 (B2r) | −4.07 [−4.68, −3.47] | **yes** / no | −0.43 [−0.98, +0.09] | 4 / 4 | no / no |
| 6 / 60 m | 13.21 (0.23) | 17.49 (0.51) | 13.31 | 23.86 (B2) | −4.27 [−4.95, −3.62] | **yes** / no | −0.10 [−0.63, +0.42] | 3 / 4 | no / no |

Detection: F 0.975 / 0.986 / 0.990; B4 0.949 / 0.960 / 0.974; CEM 0.977 / 0.988 / 0.993. All 4 F seeds are below B4's seed mean at every rung.

**Mode actions (secondary):** F − B4 −2.47 [−2.95, −2.00], −3.33 [−4.00, −2.69], −3.20 [−4.28, −2.22], F better at all rungs; F − CEM −0.95 [−1.54, −0.36] (F better), −0.51 [−1.06, +0.03], −0.13 [−0.65, +0.39] (no difference shown). Same decisions as sampled at every rung.

**Decisions (6, no multiplicity correction):** F better than B4 at 4/48, 5/54 and 6/60, so **"F beats vanilla MAPPO" holds at all three rungs**. F better than the re-tuned CEM at 4/48 only; at 5/54 and 6/60 no difference shown. **"F beats CEM" overall is not supported.** CEM is not better than F at any rung.

**Descriptive (not decision rules)** (`results/exp014/descriptive_sampled.md`, `results/exp014/cem_descriptive.md`, both from `python -m experiments.exp014_descriptive --root runs/exp012 --out results/exp014/descriptive_sampled.md --cem-out results/exp014/cem_descriptive.md`):
- **CEM tuning helped** (1000 training missions, start → chosen): 13.32 → 12.90 (48 m), 15.02 → 13.05 (54 m), 16.09 → 13.12 (60 m). On validation at 48 m the untuned start weights score 13.87 s vs 13.44 tuned (QA, informational). The re-tuned CEM is 8.5–10.5 s faster than the best untuned heuristic at each rung.
- **Gate B note 3:** chosen width w = 3.41 / 2.99 / 2.96 m. With these widths the band shift is active in 0 of the 1000 validation missions and the equal-width fallback in 0, at every rung (computed from the report at t = 0). The plateau above w = (L − 6)/(2(n − 2)) was not reached.
- **Duplicate rate:** F 0.071 / 0.103 / 0.133; B4 0.195 / 0.187 / 0.289; CEM 0.020 / 0.056 / 0.044; Sweep 0.019 / 0.108 / 0.056.
- **Per radio:** F's capped time is lowest under every radio condition except `off` (no radio) (48 m: F 13.78 vs CEM 13.65; 54 m 13.47 vs 12.74; 60 m 14.40 vs 13.38). **Post hoc** (QA's paired mission-level interval, F seed mean − CEM, radio off only; not pre-registered, no correction): 48 m +0.12 [−0.61, +0.85] (no difference, 2 of 4 F seeds faster than CEM); 54 m +0.73 [+0.10, +1.35]; 60 m +1.02 [+0.40, +1.64] (CEM faster). B4 degrades most without radio (18.6 / 19.5 / 20.8 s).
- **B4 training:** the learning rate anneals linearly to 0 over the budget (base.yaml schedule), so the last updates have KL ≈ 0 by construction. Training detection at the end is 0.93–0.99, entropy 0.77–1.15. Clip fraction averaged over all of training is 0.015–0.024, below the project's 0.05–0.3 healthy range, consistent with the pre-registered caveat that B4 is not converged at this budget.

## Interpretation
- **F vs B4.** At a fixed budget, fine-tuning the 3-drone G1-T policy for 3e5 steps beats vanilla MAPPO trained from scratch at the rung for 2e6 steps by 3.1–4.3 s (sampled). The point estimates grow with the rung (a trend, not tested). Per the pre-registration this compares two complete methods: reward, pre-training and budget accounting all differ, and B4 is not converged. It does not show that pre-training alone, or the reward alone, causes the gap.
- **F vs CEM.** The re-tuned CEM is the strong baseline. F is ahead at 48 m (−0.84 s); at 54 and 60 m the point estimates still favour F (−0.43, −0.10 s), but the intervals cross 0, and at 60 m one F seed is slower than CEM. The point estimates narrow as the team and map grow (a trend, not tested). Post hoc, without radio CEM is faster than F at 54 and 60 m and no difference is shown at 48 m, so F's lead at the larger rungs depends on communication.
- **Caveats.** F's source failed Gate S (EXP-012), so all F results carry that label. Validation split only; no test-split result. 4 seeds per learned arm; CEM is one deterministic policy tuned on training missions. Multiplicity: under a Bonferroni correction for the 6 decisions, the 4/48 F − CEM result only just survives ([−1.67, −0.02], QA); the F − B4 results survive easily.

## Decision
- **Test split (EXP-015, 2026-12-07):** F better than B4 confirmed at all three rungs. F better than CEM at 4/48 m does not hold on test (−0.62 [−1.38, +0.14]) and is withdrawn; no difference is shown at any rung. Without radio, CEM is faster at 5/54 and 6/60 m (pre-registered HR1) and F's gap to CEM depends on communication at every rung (HR2). The test results are the results (experiments/EXP-015-test-confirmation.md).
- Record: F beats vanilla MAPPO (B4 reward, size-free networks, 2e6 steps from scratch) at all three rungs. F beats the re-tuned CEM at 4/48 only; at 5/54 and 6/60 no difference is shown.
- Claims for the paper: "fine-tuned transfer outperforms rung-trained vanilla MAPPO at every rung" and "beats the CEM-tuned scripted policy at 4 drones / 48 m; no difference shown at 5 / 54 m and 6 / 60 m". Not claimed: "beats CEM" at 5 or 6 drones, nor "matches CEM" (no equivalence margin was pre-registered).
- Next steps are the user's decision. Possible: a longer F fine-tune at 54/60 m, a no-radio analysis of F vs CEM, or test-split confirmation (needs the user's permission).

## QA
- **Attempt 1: PASS WITH NOTES** (docs/qa/QA-EXP014-2026-12-07.md). Tables reproduced byte-identically, hashes 111/111, all six decisions follow the rules. Notes 1–8 applied: "matches CEM" wording removed; no-radio claim corrected and labelled post hoc; trends labelled untested; `cem_descriptive.md` now produced by `experiments/exp014_descriptive.py --cem-out`; Bonferroni remark; B4 clip fraction; B4 commit location; untuned-weights validation score.
