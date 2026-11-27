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
(to be filled after the runs)

## Deviations
All made before any EXP-001 run started.
1. B7 advantage changed per D-006 (validator found KL 0.10–0.25 with the original OQ-16 design under setting E).
2. Logging added: separate actor/critic gradient norms and the joint-clip fraction (D-007); no change to learning.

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

## Interpretation / Decision / QA
(to be filled)
