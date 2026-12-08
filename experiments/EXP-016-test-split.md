# EXP-016 Final test-split evaluation (fast simulator)

- **Status:** results recorded (all methods on test_fast); awaiting QA (approved by the user on 2026-12-05: "can you do the test runs and report results").
- **Type:** evaluation only. No training, no tuning, no checkpoint selection.

## Plan (written before any test-split evaluation)
- Split: `test_fast`, missions 30,000,000–30,000,599 (600 missions × 5 radio conditions, crossed design), fast simulator, standard task.
- Actions: sampled (primary rule, D-004). Each checkpoint is evaluated once. The ledger refuses a second test evaluation of the same checkpoint, so mode actions are not run on the test split.
- Frozen methods with checkpoints available locally:
  - G1 (Expected Detection), seeds 0–3: `runs/exp008/g1/seed*/final.pt` (same files as `runs/exp002/g1`).
  - G1-T (Time-Aligned Objective), seeds 0–3: `runs/exp008/g1t/seed*/final.pt`.
  - Scripted references B1 (Sweep), B2 (Greedy, Radio-Aware Greedy), and B3 (Transit, Lookahead, Miss-Likelihood), using the same code.
- Not run in this batch: B4–B7 (MAPPO and the learned baselines). Their `final.pt` files are only on Google Drive (`MyDrive/drone-marl/exp001`) and are not in this checkout. They can be evaluated once later, on the same missions.
- `test_bullet` (PyBullet transfer) is not part of this batch.
- Analysis: `eval.compare` on the test split with baseline G1, the same statistics as on validation (two-level bootstrap, 10,000 resamples, claim rule 4/4 seeds). Pre-registered question: does the validation ranking G1-T < G1 < best B3 hold on unseen missions?
- Copies of the run directories are kept in `runs/test_final/` so that the validation files stay untouched.

## Deviation during the run
- The local G1 files (`runs/exp002/g1/*/final.pt`, copied to `runs/exp008/g1/`) are not valid torch archives (not zip files; sha256 f45ee1f1… for seed 0 instead of the validated 4d87e810…). G1 seed 0 failed while loading, before `ledger.begin`, so no test-split use was recorded.
- The original checkpoints were downloaded from the Modal volume (`exp002/g1_seed{0..3}/g1/seed{0..3}/final.pt`). Their sha256 values equal the keys of the validation evaluations in `results/exp002/eval_ledger.jsonl` (4d87e810…, 6d4d7afb…, 14ed5ad9…, c2d2cab6…). They were placed in `runs/test_final/g1/seed*/` and evaluated.
- The G1-T checkpoints that were evaluated (ccaf9110…, e896132d…, 6f4d80ab…, e4c793cb…) equal the `checkpoint_sha256` of their validation evaluations.
- The corrupt local copies in `runs/exp002/g1` and `runs/exp008/g1` are left as they are (follow-up: replace them with the Modal originals).

## Code version check
- The test evaluations ran at e89ba02, which is later than the training commits (a44b784 / 515a5b0 / b3bd823). Between them, `sim/`, `belief/` and `eval/` gained the hard, mismatch and private variants.
- Reproduction at e89ba02 on validation missions 20000000–20000099 (5 radios):
  - G1-T seed 0, mode actions: found, time and capped_s are identical in 500 of 500 episodes. duplicate, searches and coverage differ in 1–2 episodes (CPU vs the original CUDA).
  - Sampled actions differ (the random stream depends on the device: the originals ran on CUDA, the test runs on CPU).
  - Scripted B3 Transit and B2 Greedy: all 11 arrays are identical.
- `eval.compare` refuses because each run's evaluation commit must equal its training commit. With the user's approval (2026-12-05), `runs/test_final/compare_test.py` relaxes only that check and accepts the evaluation commit e89ba02. All other checks in compare run unchanged.
- Outputs: `runs/test_final/compare_sampled/table.md` (baseline G1) and `runs/test_final/compare_sampled_vs_g1t/table.md` (baseline G1-T).

## Results: B4–B7 and the comparisons against B4 (added 2026-12-05)
- The B4–B7 checkpoints (seeds 0–3) came from Drive via a Colab-made zip. All 16 sha256 values equal the validation ledger keys in `results/exp001/eval_ledger.jsonl` (`runs/test_final/place_baselines.py`). Outputs: `runs/test_final/compare_b4_baselines/`, `compare_b4_g1/`, `compare_b4_g1t/` (baseline B4; same relaxed commit check).
- Capped time, mean ± SD over seeds (test; validation in brackets):
  - B4 MAPPO 22.94 ± 0.73 [22.37]
  - B5 IPPO 23.16 ± 0.73 [22.55]
  - B6 Entropy Shaping 23.78 ± 0.66 [23.10]
  - B7 COMA Baseline 22.68 ± 0.82 [22.20]
- Detection: B4 0.742, B5 0.724, B6 0.732, B7 0.741.
- Differences vs B4:
  - B5 +0.21 s [−1.01, +1.44] 2/4; B6 +0.83 [−0.33, +2.03] 0/4; B7 −0.26 [−1.52, +1.07] 3/4. As on validation, no difference is detected.
  - **G1 − B4: −9.22 s [−10.28, −8.15], 4/4; detection +0.206 [+0.183, +0.229], 4/4: gain claim, replicated on test** (validation −9.33).
  - **G1-T − B4: −9.54 s [−10.60, −8.46], 4/4; detection +0.200 [+0.176, +0.224], 4/4: gain claim.**

## Results: statistics vs G1 and the scripted references (two-level bootstrap, 10,000 resamples; claim rule: interval excludes 0 and 4/4 seeds)
- **G1-T − G1: −0.32 s [−0.83, +0.21], 4/4 seeds. No gain claim on the test split:** the interval includes 0. Detection −0.006 [−0.016, +0.005], 2/4.
- B3 Transit − G1: +0.09 s [−0.76, +0.96]: no detectable difference.
- Scripted − G1-T (positive means G1-T is faster):
  - B3 Transit +0.41 s [−0.41, +1.24]: not significant.
  - B3 Miss-Likelihood +1.21 [+0.36, +2.08]; B3 Lookahead +1.61 [+0.79, +2.44].
  - B2 Greedy +8.11 [+6.77, +9.45]; B2 Radio-Aware +8.67 [+7.39, +9.91]; B1 Sweep +13.78 [+12.48, +15.01].
- Reading: on unseen missions G1-T is the fastest method in the mean and in every seed, but its advantage over G1 (validation: −0.48 s, a gain claim) and over B3 Transit is not statistically confirmed on the test split. The learned methods lose about 0.7–0.8 s from validation to test, while the scripted references do not, which suggests some optimism in the validation numbers (all design choices were made on validation).

## Results (descriptive, test_fast, sampled)
| Method | Capped time (s), seeds 0–3 | Mean ± SD | Validation |
|---|---|---|---|
| G1-T (Time-Aligned Objective) | 13.58, 13.44, 13.21, 13.39 | 13.40 ± 0.16 | 12.56 ± 0.23 |
| G1 (Expected Detection) | 13.84, 13.82, 13.76, 13.47 | 13.73 ± 0.17 | 13.05 ± 0.11 |
| B3 Transit (best scripted) | — | 13.81 | 14.07 |
| B3 Miss-Likelihood / Lookahead | — | 14.62 / 15.02 | 14.93 / 14.01 |
| B2 Greedy / Radio-Aware | — | 21.51 / 22.07 | 21.72 / 21.81 |
| B1 Sweep | — | 27.18 | 27.59 |

- G1-T − G1, by seed index (each seed is trained independently, so the pairing is nominal): −0.26, −0.38, −0.56, −0.08 s (4/4).
- G1-T − B3 Transit: −0.23, −0.37, −0.60, −0.42 s (4/4). G1 − B3 Transit: +0.03, +0.01, −0.05, −0.34 s (2/4).
- Detection rate: G1-T 0.934–0.949, G1 0.944–0.951, B3 Transit 0.948. No crashes.
- Per radio (reliable / scattered / burst5 / burst25 / off): G1-T 13.18 / 13.18 / 13.22 / 13.53 / 13.91; G1 13.44 / 13.37 / 13.79 / 13.79 / 14.24; B3 Transit 13.66 / 13.53 / 13.80 / 13.64 / 14.42.
- Both learned methods are about 0.7–0.8 s slower on test than on validation; B3 Transit is 0.26 s faster. The learned methods' margin over the scripted reference shrinks from about 1.5 s (G1-T, validation) to about 0.4 s.
