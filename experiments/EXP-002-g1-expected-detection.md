# EXP-002: G1 expected-detection reward and survival discount (Phase 5, increment G1)

- Date / author / git commit: 2026-11-28, implementation agent; commit recorded in every run's `manifest.json`
- Increment: G1. Parent: B4 (vanilla MAPPO, setting E), EXP-001.
- Written **before** any G1 code or run. Changes after the first result are listed under "Deviations".

## Hypothesis
Replacing the sampled detection reward with its expectation under the exact global posterior, `q_t`, and discounting by `γ(1 − q_t)` (guide 8, G1) reduces the variance of the policy gradient and improves the policy B4 reaches at the same budget, without changing the optimal policy.

## Change (one research change, flag `reward.expected_detection`, default off)
- Reward `r̃_t = q_t − c` on running steps (c = 0.001). On a crash step, `q_t = 0` and `r̃_t = −c − 1`.
  - `q_t = Σ_p w*_p [1 − Π_{i∈S_t}(1 − P_d · 1[‖x_p(t) − z_i‖ ≤ R])]`, using global weights before the step's miss update (product formula).
- Discount `γ̃_t = γ(1 − q_t)`. In GAE, `γ(1 − done_t)` becomes `γ̃_t (1 − crash_or_timeout_t)`.
- Training rollouts do not end on a real detection: they run until crash or step 100, and the belief treats every scan as a miss. **Evaluation is unchanged** (real detection, real termination).
- **D-011 (user):** the return-normalisation (ValueNorm) statistics stay unweighted. The PPO policy, value and entropy terms of step t are weighted by the survival probability `s_t = Π_{k<t}(1 − q_k)`, normalised to mean 1 over the rollout. Advantage normalisation uses the same weights. This keeps B4's state distribution, so G1 tests only the reward-noise reduction.
- **D-012 (user):** the 2e6-step budget counts survival-weighted steps `Σ s_t`. Actual simulated steps are logged.
- Training-rollout statistics (log only): `found` and `time_s` from the first real detection; `return` = mean survival-weighted sum of `r̃`.

## Fixed setup (same as the parent)
Setting E, `configs/base.yaml`; standard task; training radios uniform; seeds 0, 1, 2, 3 (D-010); evaluation per EXP-001: validation split (1000 missions × 5 radios), `final.pt`, sampled actions primary, mode secondary. Parent numbers: B4 runs of EXP-001 (commit b3bd823). G1 code must reproduce B4 bit for bit with the flag off (regression test), which is what allows comparing with runs from the earlier commit.

## Tests written before training
1. Flag off: a short B4 training run (CPU) gives bit-identical weights and log rows to commit b3bd823 (golden values).
2. `q_t` is 0 when nobody scans, lies in [0, 1] and is monotone in the number of non-overlapping scans. Overlapping scans give `1 − 0.25²` for a particle inside both footprints.
3. Calibration in a G1 rollout: before the first real detection, the mean realised detection indicator equals the mean `q_t` (binomial 95% interval).
4. GAE matches a hand-computed 5-step example with given `q_t`. The product of `γ̃` equals `γ^t s_t`.
5. Environment: `terminate_on_detection=False` keeps missions running after detection, keeps the first detection time, and leaves the default behaviour unchanged.
6. Survival weights: `s_0 = 1`, `s_t = Π_{k<t}(1 − q_k)`, and with `q = 0` everywhere the weighted losses equal the unweighted ones. Budget accounting is survival-weighted.

## Pilot
1 seed (900), about 10 updates, local or Modal. Check PPO diagnostics (KL, clip fraction, entropy, explained variance), the value scale and `q_t` statistics. The pilot is not part of the result.

## Metrics, statistics and decision rule (pre-registered)
- Primary: capped time (validation, sampled), G1 − B4, two-level bootstrap (10,000 resamples). Gain claim: the 95% interval lies below zero **and** 4 of 4 seeds agree (D-008/D-010). Secondary: detection, crash, mode actions, per radio (exploratory).
- Guide 8 measures, reported descriptively:
  - learning speed: training steps until the training-rollout detection rate first reaches B1's validation detection (0.811), as a 10-update moving average;
  - gradient-variance proxy (`experiments/grad_variance.py`): spread of the policy-gradient estimate across 8 independent rollout batches of 64 training missions at fixed weights, at `final.pt` of every G1 and B4 run (snapshots hold only the actor, so earlier points cannot be measured; changed before any run). Reported: trace of the covariance, squared mean norm, and their ratio.
- All claims are stated "at 2e6 joint steps" (B4 is not converged there, EXP-001).
- **Decision:** keep G1 if the primary claim holds. If no claim but the direction is favourable (G1 mean better, ≥ 3 of 4 seeds) and there is no regression in detection or crash, **keep provisionally** and say so. If G1 is worse (interval above zero), **drop**. Otherwise inconclusive: report, and ask the user before stacking G2 on it.

## What would count against the setup
- KL ≥ 0.03, NaNs, entropy below 0.1 before half of training: investigate before reporting.
- The flag-off regression test failing: no G1 result is reported.

## Pilot (not part of the result)
Modal T4, commit f073a1e, seed 900, 10 updates (1.7 min, about $0.02). A first attempt at ffe9a87 crashed at the first log line: `algos/train.py` printed the now-float step count with an integer format. Fixed in f073a1e, with a G1 train-CLI test.
- PPO diagnostics: approx-KL 0.004–0.008, clip fraction 0.017–0.094 (in band from update 3), entropy 2.19 → 1.91 (smooth), explained variance 0.46 → 0.89.
- Budget accounting: about 22,400 survival-weighted steps in update 1, falling to about 13,450 by update 10 as detections become likely, against about 25,000 simulated. The pilot suggested a similar number of updates to B4 (D-012). That turned out wrong: the full runs had 247–250 updates (see the D-012 correction).
- Time per update: 2.6 s rollout + 6.6 s update on T4.
- Training-rollout detection rose from 0.22 to 0.73 in 10 updates. Descriptive only, on a non-reporting seed.

## Results
G1 runs: Modal T4, commit 515a5b0 (training and evaluation), seeds 0–3, 247–250 updates, 2.0e6 survival-weighted steps (6.32–6.39e6 simulated), 44 min per run, about $2.49 in total. Parent B4: the EXP-001 runs (commit b3bd823, Colab T4). Both are evaluated on the validation split (1000 missions × 5 radios), batch 100, CUDA, with the same evaluation code. The comparison is run with `--parent-commit b3bd823` (flag-off bit-identity test, `tests/test_g1.py`). Tables: `results/exp002/`. Evaluation ledger: 18 entries, all validation. They cover the 8 final evaluations and 1 of the 4 u0070 evaluations: three u0070 entries were lost when parallel Modal jobs appended to one file. The u0070 evaluation outputs themselves are complete.

**Primary (sampled actions), mean ± SD over 4 seeds**

| method | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|
| B4 | 22.37 ± 1.31 | 0.749 ± 0.025 | 0.004 | 0.193 | 18.3 |
| **G1** | **13.05 ± 0.11** | **0.957 ± 0.003** | 0.000 | 0.033 | 22.3 |
| B3 CEM lookahead (scripted) | 14.01 | 0.949 | 0 | 0.016 | 22.0 |

**G1 − B4 (two-level bootstrap, 10,000 resamples):** capped time −9.33 s [−10.52, −7.93], 4/4 seeds; detection +0.208 [0.180, 0.234], 4/4. **Gain claim on both** by the pre-registered rule.

**Mode actions (secondary):** G1 13.13 ± 0.12 s vs B4 24.74 ± 2.12 s, −11.61 [−13.31, −9.47], 4/4. Detection 0.956 vs 0.672. Under G1, sampled and mode differ by only 0.08 s (B4: 2.4 s).

**Compute-matched check (exploratory, added after the main result).** The G1 snapshot at update 70 (1.79e6 *simulated* steps, less than B4's 2.0e6, and 70 updates vs B4's 148–157) was evaluated the same way (sampled; `results/exp002/table_sampled_u0070_compute_matched.md`): 14.27 ± 0.38 s, detection 0.932 ± 0.007. Against B4: −8.10 [−9.33, −6.71], 4/4. Most of the gain remains at matched simulation (exploratory), so it is not explained by G1's extra simulation or extra updates.

**Learning speed (training rollouts, pre-registered measure):** G1 reaches B1's validation detection rate (0.811) as a 10-update moving average after 25–29 updates (0.34–0.39e6 survival-weighted, 0.64–0.74e6 simulated steps). B4 never reaches it in 2e6 steps (final 0.72–0.76). Learning curves: `results/exp002/learning_curves.md`. G1's last-50-update slope is −0.24 to +0.33 s per 100 updates, so it has plateaued. B4 is still falling at −2.3 to −3.5.

**Per radio (exploratory, sampled):** G1 12.86–13.05 s on the four links, 13.53 s with the radio off (+0.6 s). B4 loses about +0.5 s with the radio off.

**Exploratory, not pre-registered: G1 vs the CEM planners** (`experiments/g1_vs_cem.py`, output `results/exp002/g1_vs_cem.txt`; mission-level bootstrap, G1 averaged over seeds; ignores seed variance, which is small for G1, SD 0.11 s): vs B3 lookahead −0.96 s [−1.53, −0.40]; vs B3 transit −1.03 [−1.65, −0.41]; vs B3 miss-likelihood −1.88 [−2.55, −1.21].

**PPO diagnostics (all 4 runs, from `eval.compare`):** mean approx-KL 0.0041–0.0046. Clip fraction 0.051–0.057 (55–63% of updates in band; out-of-band updates are below 0.05, mostly late, when the learning rate decays). Explained variance rises from 0.28–0.69 (first 10 updates) to 0.99 (last 10). Entropy 2.19 → 0.40–0.42, no collapse before half of training. No NaNs. Gate failures: none.

**Gradient-variance proxy: not measured yet.** `experiments/grad_variance.py` needs the `final.pt` of the B4 and G1 runs. B4's (19.8 MB each) are on Drive, above the Drive connector's 10 MB limit. The local copies of G1's were truncated during download (QA G1 attempt 1); the intact files are on the Modal volume. It is descriptive only and no decision depends on it. Owed: run it on Modal with B4's final.pt uploaded there.

## Deviations
1. Gradient-variance measurement point changed to `final.pt` before any run (snapshots hold only the actor); then not yet measured, because B4's checkpoints are not available locally (see Results). Owed.
2. The compute-matched snapshot evaluation (update 70) and the G1-vs-CEM bootstrap were added after the main result, as exploratory checks. They are labelled as such and change no pre-registered conclusion.
3. `cloud/modal_runs.py` gained a snapshot-evaluation function (committed after 515a5b0). The evaluated code is still 515a5b0 (`DRONE_COMMIT` pin), and the evaluation code itself is unchanged.
4. QA G1 attempt 1 (FAIL, docs/qa/QA-G1-2026-11-28.md) found the G1 trainer path under-tested and a hash list that included truncated local checkpoint copies. Fixes, with no retraining or re-evaluation:
   - The G1 step `q` and the weighted terms are now named functions (`g1_step_q`, `normalise_weights`, `weighted_normalise`, `weighted_terms` in `algos/mappo.py`). A CPU fingerprint confirms that the B4 path (golden from b3bd823) and the G1 path are both bit-identical before and after.
   - Five trainer-level tests: target recomputation, pre-update `q` by replay, a crash step with `q > 0`, the weighted terms by hand, and an update that ignores near-zero-weight steps. All 14 QA mutants are now caught (`results/exp002/g1_mutants_after.txt`).
   - The hash list no longer lists `.pt` files; evaluated checkpoints are identified by the hash recorded at evaluation time.
   - The update-70 evaluation ledger lost entries when four Modal jobs appended to one file at once. It now holds only seed 3's entry; the evaluation outputs themselves are complete. `cloud/modal_runs.py` now writes one ledger per run.

## Interpretation
1. **G1 is a large, robust gain at 2e6 joint steps:** 9.3 s faster than B4 (about 42%), and detection 0.957 vs 0.749. All four seeds agree, and G1's seed spread (SD 0.11 s) is about 12 times smaller than B4's (1.31 s). The gain survives matching the simulation budget (update 70: −8.1 s).
2. **The mechanism is consistent with the hypothesis, but not measured.** G1's critic explains 0.99 of the variance of its own (expected-detection) return, against about 0.5 for B4 on its sampled return. These targets differ, so the two numbers are not like-for-like. They say only that G1's regression target is much more predictable, which is what removing the detection coin flip should do. G1 learns much faster per update and plateaus within the budget, whereas B4 is still improving. The direct gradient-variance measurement is still owed, so "lower gradient variance" is a hypothesis, not a finding.
3. **"Same optimal policy, better learning" fits the data, but the run does not prove it.** B4 is not converged, so the claim is "G1 learns a much better policy within the same budget". Whether B4 would eventually match G1 is the 5e6-step question (owed).
4. G1's learned policy matches or slightly beats the scripted CEM planners (exploratory). Communication still matters little on the standard task (+0.6 s with the radio off), so the hard task is needed before G3/G5.
5. Limitations: 4 seeds. Different hardware and session for the parent (Colab T4) and G1 (Modal T4), with the same GPU model and the same evaluation code and settings. The parent runs come from an earlier commit, justified by the bit-identity test.

## Decision
**Keep G1.** The pre-registered primary claim holds (capped time and detection, sampled, 4/4 seeds, interval far from zero). G1 becomes the parent configuration for G2 (`reward.expected_detection: true`), with reference 13.05 ± 0.11 s and 0.957 detection (validation, sampled, seeds 0–3, at 2e6 survival-weighted joint steps). Owed before the final paper table: the gradient-variance proxy, and the 5e6-step B4 check (now also needed to say whether B4 eventually catches up). Note (2026-12-04): the 5e6-step B4 check was done in EXP-005 (one seed).

## QA
Attempt 1 FAIL (docs/qa/QA-G1-2026-11-28.md): the trainer path was under-tested, and the hash list included truncated checkpoints. Attempt 2 **PASS WITH NOTES** (docs/qa/QA-G1-2026-11-28-r2.md). No leakage found; the result was reproduced independently, including under the parent's own evaluation code.
