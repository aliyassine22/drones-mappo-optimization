# EXP-001: Baselines B4–B7, standard task, 5 seeds (Phase 4, part 1 of 2)

- Date / author / git commit: 2026-11-27, implementation agent; commit recorded in every run's `manifest.json`
- Increment: baseline (Phase 4). Not a research claim; defines "better" for G1–G6.
- Written **before** any run of this experiment. Changes after the first result are listed under "Deviations".

## Question
How do vanilla MAPPO (B4), IPPO (B5), MAPPO + entropy potential shaping (B6) and MAPPO + COMA-style counterfactual (B7) perform at the full budget on the standard task, against the scripted references B1–B3?

## Configuration (fixed)
- Configs: `configs/b4_mappo.yaml`, `b5_ippo.yaml`, `b6_shaping.yaml`, `b7_coma.yaml`, all over `configs/base.yaml`.
- Training setting: EXP-000 candidate E for every method (docs/DECISIONS.md D-001): 4 minibatches, 5 epochs, lr 1e-3 linear decay, entropy 0.01→0.001, clip 0.2, γ 0.995, λ 0.95, max grad-norm 10, 256 missions per rollout, 2048 particles. B6 `shaping_coef = 1.0` and B7 design (OQ-16) are provisional and untuned; stated as limitations.
- Task: `difficulty: standard`. Training radios uniform over the five conditions per mission (OQ-14).
- Budget: 2,000,000 joint steps per run (every simulated mission-step counted). One run per (method, seed).
- Training seeds: 0, 1, 2, 3, 4 (D-005). Missions sampled from the train range only (asserted in code).
- Compute: Google Colab GPU, outputs on Google Drive (D-003). Each run writes `manifest.json` (commit, versions, device, config hash).

## Evaluation (fixed)
- Split: **validation only**, all 1000 missions (20,000,000–20,000,999), each replayed under all five radio conditions (crossed design). Test splits are **not** used in this experiment.
- Checkpoint: `final.pt` only (no mid-training fallback).
- Action rule: sampled actions primary, mode secondary (D-004). Same rule for every learned method.
- Scripted references on the same missions and radios: B1 sector sweep, B2 greedy and radio-aware greedy, B3 CEM (transit, lookahead, miss-likelihood).
- Per-mission, per-radio results are saved for every evaluated policy.

## Metrics and statistics (fixed)
- Primary: mean capped time to first detection (misses at 50 s), lower is better.
- Secondary: detection rate (higher better), crash rate (lower better), duplicate-scan rate, coverage. Never claim on secondary metrics alone.
- Per method: mean ± SD over the 5 seeds.
- Comparisons vs B4 (B5, B6, B7): paired difference with a **two-level bootstrap** (resample seeds, then missions as clusters, 10,000 resamples) and the guide's rule: 95% interval excludes zero **on the improving side** and ≥ 4 of 5 seeds agree **in that direction**. Per-radio results are exploratory.
- PPO diagnostics per run (Gate 4): mean approx-KL (< 0.03), clip fraction (0.05–0.3), explained variance trend, entropy trend.

## What would count against the setup
- Any run with mean KL ≥ 0.03, NaNs, or entropy collapse to < 0.1 before 50% of training is flagged and investigated before its numbers are reported.
- If B4 does not beat B1 sweep on capped time, the training is suspect (EXP-000 pilots did) and is investigated before reporting.

## Not in this experiment (next)
- Hard task (Phase 4, part 2), 5e6-step convergence check for B4 (guide 7.1), test splits.

## Results
Seeds 0–3 for every method (D-008). 2,000,000 joint steps per run (144–157 updates), Colab Tesla T4, commit b3bd823 for every training run, evaluation and scripted reference (checked by `eval.compare`). Validation split only: 1000 missions x 5 radios. Full tables: `results/exp001/table_sampled.md`, `results/exp001/table_mode.md`. Raw runs: Drive `MyDrive/drone-marl/exp001`, local copy `runs/exp001`; sha256 of every raw file used in `results/exp001/raw_files_sha256.txt`. Evaluation ledger copied to `results/exp001/eval_ledger.jsonl`: 84 entries, all on the validation split, none on a test split.

**Primary (sampled actions), mean ± SD over 4 seeds**

| method | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|
| B4 MAPPO | 22.37 ± 1.31 | 0.749 ± 0.025 | 0.004 | 0.193 | 18.3 |
| B5 IPPO | 22.55 ± 0.42 | 0.734 ± 0.015 | 0.003 | 0.212 | 18.5 |
| B6 MAPPO + shaping | 23.10 ± 0.78 | 0.735 ± 0.013 | 0.004 | 0.181 | 19.6 |
| B7 MAPPO + COMA baseline | 22.20 ± 0.84 | 0.748 ± 0.023 | 0.002 | 0.184 | 18.6 |
| B1 sector sweep | 27.59 | 0.811 | 0 | 0 | 35.7 |
| B2 greedy | 21.72 | 0.780 | 0 | 0.053 | 20.9 |
| B2 radio-aware greedy | 21.81 | 0.772 | 0 | 0.237 | 18.7 |
| B3 CEM transit | 14.07 | 0.953 | 0 | 0.012 | 24.9 |
| B3 CEM lookahead | 14.01 | 0.949 | 0 | 0.016 | 22.0 |
| B3 CEM miss-likelihood | 14.93 | 0.950 | 0 | 0.034 | 23.2 |

**Differences vs B4 on capped time (method − B4; two-level bootstrap, 10,000 resamples; claim needs 4/4 seeds)**

| method | sampled: diff [95% CI], seeds better | mode: diff [95% CI], seeds better |
|---|---|---|
| B5 | +0.18 [−1.07, 1.60], 2/4 | +0.13 [−1.93, 2.54], 3/4 |
| B6 | +0.73 [−0.65, 2.25], 1/4 | +1.45 [−0.65, 3.82], 1/4 |
| B7 | −0.18 [−1.57, 1.38], 3/4 | −1.43 [−3.29, 0.76], 4/4 |

No gain claim on either action rule. Detection differences vs B4 also have intervals that include zero.

**Scripted vs B4 (sampled; mission-level bootstrap with B4 averaged over seeds, so B4's seed variance is not included; QA's two-level recomputation widens the intervals without changing any conclusion):** B1 sweep is 5.22 s slower [4.20, 6.28]. B2 greedy is 0.65 s faster [−1.59, 0.31] (not significant) with higher detection (+0.031 [0.007, 0.053]). The three B3 CEM-tuned scripted policies are 7.4–8.4 s faster (all intervals exclude zero) with about +0.20 detection.

**Secondary (mode actions):** every learned method is worse with mode actions (B4 24.74 ± 2.12 s, B5 24.87, B6 26.19, B7 23.31). B7 is the least affected.

**Per radio (exploratory, sampled):** the radio barely matters for the learned methods. Under "off", B4 loses 0.4–0.6 s compared with the other radios, B5 about 1 s, B6 about 1.5 s and B7 about 0.3 s.

**Supplementary: B4 vs B5 on 5 seeds (0–4)** (`results/exp001/table_b4b5_5seeds_*.md`, commit b3bd823, clean tree). Sampled: B4 22.92 ± 1.66 s, B5 22.59 ± 0.37 s, B5 − B4 = −0.33 [−1.73, 1.19], 4/5 seeds, no claim. Mode: B4 25.60 ± 2.66, B5 24.56 ± 1.35, B5 − B4 = −1.04 [−3.31, 1.50], 4/5, no claim. In the 5-seed table's scripted section (mission-level intervals), B2 greedy shows as faster than B4 (−1.20 [−2.12, −0.24]); QA's two-level interval −1.20 [−2.81, 0.51] includes zero, so "about greedy level" holds. Seed 4 of B4 is the weakest B4 seed (sampled 25.1 s), which raises the 5-seed B4 mean by 0.55 s over the 4-seed figure.

**Learning curves** (`results/exp001/learning_curves.md`, training rollouts, from `experiments/learning_curves.py`): B4's training capped time (10-update moving average) falls from 25.8–26.8 s at update 50 to 21.6–23.5 s at the end (2.3–5.2 s lower), and the slope over the last 50 updates is negative in all four B4 seeds (−2.3 to −3.5 s per 100 updates). B5–B7 show the same in 10 of 12 runs. **B4 is not converged at 2e6 joint steps.**

**Gate 4 diagnostics (all 16 runs, from `eval.compare`):** mean approx-KL 0.0052–0.0064 (< 0.03). Mean clip fraction 0.064–0.083, with 69–79% of updates inside the 0.05–0.3 band. No entropy collapse: entropy goes from 2.19 to a final 0.43–0.67. No NaNs. Budget reached in every run. Explained variance rises over training (last 10 updates 0.44–0.60); B7 starts negative (−0.72 to −0.16), as expected for its Q critic early on. Failures flagged: none.

**Pre-registered sanity check:** B4 beats B1 sweep on capped time (5.2 s, interval excludes zero), so the training is not suspect by the stated rule.

## Interpretation
1. **No difference was detected between the four learned baselines** at this budget. The 95% intervals vs B4 (sampled) still allow differences of up to about 1.6 s (B5), 2.3 s (B6) and 1.6 s (B7), so this is not evidence that the methods are equal. Neither shaping (B6) nor the COMA-style baseline (B7) shows a measurable gain over vanilla MAPPO, and the centralised critic (B4) shows none over independent critics (B5). Under mode actions each B7 seed is below the B4 seed average (4/4), but the interval includes zero; the seeds are compared with the B4 average, not paired, and B4's best mode seed (21.7 s) beats every B7 seed. It is not a claim.
2. **On capped time the learned policies are at about greedy level (≈ 22 s) and far behind the CEM-tuned scripted policies (≈ 14 s).** On detection they are below every scripted policy, including B1 sweep (+0.062 [0.034, 0.089] for sweep) and B2 greedy (+0.031). That gap is what G1–G6 have to close.
3. **Exploratory:** turning the radio "off" costs B4 about 0.5 s. That is not evidence that the learned policies ignore communication. The scripted planners, which do use received scans, also lose only −0.3 to +1.0 s under "off" (B3 lookahead +1.0, B3 miss-likelihood −0.3), so on the standard task communication may simply matter little. Whether communication can matter is a hard-task question (guide 7.2) and is owed before G3/G5 are judged.
4. **Sampled actions beat mode actions by 1–3 s** for every learned method. Spreading the drones out apparently still relies on action randomness. This is a hypothesis, not tested here.
5. **Limitations:** 4 seeds (D-008). B6's coefficient and B7's design are untuned (stated before running). Joint gradient clipping (D-007). **B4 is still improving at the 2e6-step budget** (learning curves above), so B4's number is "B4 at 2e6 joint steps", not converged performance. A method that learns faster could look better at this budget without a better final policy. The 5e6-step check (guide 7.1) is owed. B4 has the largest seed SD (1.31 s); with a 4/4 rule against the B4 average, expect inconclusive G-increment results to be common.

## Decision
- **B4 (vanilla MAPPO, setting E) is the parent configuration for Phase 5.** Reference number for "better": 22.37 ± 1.31 s capped time, 0.749 detection (sampled, validation, seeds 0–3). G1 uses the same budget, setting and evaluation. **Every G1 comparison is stated as "at 2e6 joint steps"**, because B4 is not converged there. G1's seed count must be decided before G1 runs (OQ in docs/OPEN_QUESTIONS.md). B4 has 5 finished seeds, so G1 can be compared on 0–3 or on 0–4.
- B5–B7 are kept as recorded baselines with null results vs B4. None replaces B4.
- Still owed before the paper's baseline table is final, without blocking G1: hard-task baselines (Phase 4 part 2), the 5e6-step B4 check, and B6/B7 seed 4 if 5 seeds are wanted (D-008).
- Note (2026-12-04): the G1 seeds were settled by D-010 (seeds 0–3). The hard task was done in EXP-004; the 5e6-step B4 check and B6/B7 seed 4 were done in EXP-005.

## Deviations
All made before any EXP-001 run started.
1. B7 advantage changed per D-006 (validator found KL 0.10–0.25 with the original OQ-16 design under setting E).
2. Logging added: separate actor/critic gradient norms and the joint-clip fraction (D-007); no change to learning.

Made after runs started (2026-11-28), before any affected result existed:
3. **Seeds 0–3 for the main analysis (D-008).** Colab stopped during B6 seed 4 (after its update-50 snapshot, about a third of the roughly 150 updates; the run's log.jsonl did not sync to Drive) and B7 seed 4 never started. The user chose to skip both rather than wait. Every method is compared on seeds 0–3; the claim rule becomes 4 of 4 seeds agreeing (ceil(0.8 x 4)). B4 and B5 seed 4 finished and are reported only in the supplementary 5-seed B4-vs-B5 table (Results). The partial B6 seed 4 directory on Drive is not used. Two Modal launches of these runs were stopped by the user: the first (an old Modal account) completed 3 training updates, the second (the new account) stopped during image build. Neither produced a result that is used.

## Notes known before running (for interpretation)
- B6 shaping (coef 1.0, untuned): Φ(s₀) ≈ −4.1 nats, per-step |F| ≈ 0.02 (≈ 20× the step cost) and a terminal F ≈ +4.06 because Φ is masked to 0 at termination (OQ-8). Discounted sum of F = −Φ₀ (policy-invariant, checked to 2.5e-6).
- Joint gradient clipping affects B5 most early on (D-007).
- The final rollout overshoots the 2e6 budget by up to one rollout (≈ 1.3%), slightly different per method; actual steps are reported.
- Action sampling streams differ between methods (critic construction consumes torch RNG); mission streams per seed are identical across methods.
- Sampled-action evaluation draws come from a generator seeded 0 per policy instance (per batch and radio). All methods use batch 100 on CUDA, so they share the same draws (fair for paired differences), but the numbers reproduce only with the same batch size and device type, and the reuse of one stream per batch is a slight correlation the mission bootstrap ignores (QA pre-run note).
- GPU training is not bit-reproducible (scatter_add in the belief); CPU resume is bit-exact.
- With 5 seeds the bootstrap interval is somewhat too narrow in the seed dimension (about 11%, QA); claims also require 4 of 5 seeds agreeing.
- Detection is secondary; any detection "claim" column in the comparison is descriptive only.
- QA pre-run review: docs/qa/QA-phase4-exp001-prerun-2026-11-27.md (FAIL on Colab launch path only: token on disk, no commit pin; fixed before launch).

## QA
Gate 4 (standard task): attempt 1 FAIL (docs/qa/QA-phase4-gate4-standard-2026-11-28.md), attempt 2 **PASS WITH NOTES** (docs/qa/QA-phase4-gate4-standard-2026-11-28-r2.md).
