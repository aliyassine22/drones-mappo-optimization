# EXP-003: G2 individual difference credit (Phase 5, increment G2)

- Date / author / git commit: 2026-11-28, implementation agent; commit recorded in every run's `manifest.json`
- Increment: G2. Parent: **G1** (EXP-002, PASS WITH NOTES): B4 plus `reward.expected_detection`.
- Written **before** any G2 code or run. Changes after the first result go under "Deviations".

## Hypothesis
Giving each drone its own marginal contribution to the team's detection probability improves credit assignment: it reduces duplicate scans and gives a better policy than G1 at the same budget (guide 8, G2).

## Change (one research change, flag `credit.individual`, default off; G1 stays on)
- `q_t^{−i}` = G1's `q_t` computed with drone i's scan removed (global weights before the step's miss update, product formula; 0 on crash steps). `D_{i,t} = q_t − q_t^{−i}`.
- Per-drone reward `r_{i,t} = w_T · r̃_t + w_I · D_{i,t}`, with G1's `r̃_t` (`q_t − c`, crash `−c − 1`). `w_T = 1`.
- Discount and survival weights: G1's, shared by the drones (`γ(1 − q_t)`, `s_t = Π_{k<t}(1 − q_k)`). The budget is survival-weighted (D-012).
- **D-015 (user):** one shared critic head with a one-hot drone ID, `V(s, i)`. The ID is appended after the convolutional trunk. GAE runs per drone. Per-drone advantages are normalised together with the survival weights (D-011). The value loss is the survival-weighted mean over steps and drones.
- With `w_I = 0` the per-drone rewards equal the team reward, but the critic is still `V(s, i)`. So `w_I = 0` is **not** G1, and G1 itself (flag off) is the parent.

## Fixed setup (same as the parent)
Setting E, standard task, uniform training radios, seeds 0–3 (D-010), budget 2e6 survival-weighted joint steps. Evaluation as in EXP-001/002: validation (1000 missions × 5 radios), `final.pt`, sampled primary, mode secondary, batch 100, CUDA T4. Parent numbers: the G1 runs of EXP-002 (commit 515a5b0), justified by a flag-off bit-identity test against a G1 golden fingerprint (`tests/data/g1_cpu_fingerprint_4c17303.json`).

## Sweep (D-014, user): `w_I ∈ {0.5, 1.0}`, 4 seeds each (8 runs, about $5)

## Tests written before training
1. Flag off: G1 path bit-identical to the golden fingerprint; B4 path still bit-identical to b3bd823.
2. Guide G2 properties:
   - a drone not scanning has `D_i = 0`;
   - two drones scanning the identical position split the overlap (each `D_i` is below its solo value, and their sum is below `q_t`);
   - a scan on an already-searched area (near-zero weight) gives `D_i ≈ 0`;
   - moving another drone's non-overlapping scan leaves `D_i` unchanged;
   - `D_i = 0` on crash steps.
3. Per-drone GAE equals an independent recomputation. The critic returns `(B, DRONES)` and depends on the ID. With `w_I = 0` all drones get identical rewards.
4. Comparison tool: a label-to-flags map (`g1` must have exactly G1's flags; `g2_*` the G2 flags), and `--parent-commit` accepted only with a recorded golden fingerprint for that commit (QA G1 r2, required before the G2 comparison).

## Pilot
1 seed (900), `w_I = 1.0`, 10 updates. Check PPO diagnostics, the size of `D_i`, and the per-drone value scale.

## Metrics, statistics and decision rule (pre-registered)
- Primary: capped time (validation, sampled), each `G2(w_I) − G1`, two-level bootstrap. Gain claim: 95% interval below zero **and** 4/4 seeds. Secondary: detection, crash, **duplicate-scan rate** (the guide's G2 measure), coverage, mode actions, per radio (exploratory). Learning speed as in EXP-002.
- **Selection rule (fixed now, because two values are compared on the same validation set):**
  - **Keep G2** if at least one `w_I` meets the primary claim. The stacked value is the one with the lower mean validation capped time among those that meet it. The selection effect on the reported validation number is acknowledged: the unbiased number comes from the test split, used once, at the end.
  - **Inconclusive** if no `w_I` meets the claim but one is better in mean with ≥ 3/4 seeds and no regression in detection or crash. Report it, and ask the user before stacking G3 on it.
  - **Drop** if every `w_I` is worse than G1 or inconclusive without that direction. G3 then builds on G1.
- All claims are stated "at 2e6 survival-weighted joint steps".

## What would count against the setup
- KL ≥ 0.03, NaNs, entropy below 0.1 before half of training: investigate first.
- Any flag-off fingerprint mismatch: no G2 result is reported.

## Pilot (not part of the result)
Modal T4, commit f46f996, `w_I = 1.0`, seed 900, 10 updates (1.9 min, about $0.03).
- KL 0.0057–0.0094; clip fraction 0.038–0.141; entropy 2.19 → 1.82; explained variance 0.10 → 0.90.
- Time per update: 2.8 s rollout + 7.0 s update.
- Training-rollout capped time at update 10: 23.9 s (G1's pilot on the same seed: 26.3 s). Descriptive only.

## Results
G2 runs: Modal T4, commit 5f32837 (training and evaluation), seeds 0–3 for each `w_I`, 251–259 updates, 2.0e6 survival-weighted steps, about 59 min wall time for all 8 in parallel, about $5.68. Parent G1: EXP-002 runs (commit 515a5b0). Scripted references: EXP-001 (b3bd823). Compared with `--parent-commit 515a5b0 b3bd823`; both have golden fingerprints, and the compare tool checks each label's flags and `credit_w_individual`. Tables: `results/exp003/`. Evaluation ledger: 32 entries (start and finish records of the 16 evaluations), all validation.

**Primary (sampled), mean ± SD over 4 seeds**

| method | capped time (s) | detection | duplicate rate | coverage |
|---|---|---|---|---|
| G1 (parent) | 13.05 ± 0.11 | 0.957 ± 0.003 | 0.033 | 22.3 |
| G2, w_I = 0.5 | 12.96 ± 0.18 | 0.958 ± 0.005 | 0.038 | 21.7 |
| G2, w_I = 1.0 | 13.37 ± 0.28 | 0.954 ± 0.003 | 0.050 | 21.8 |

**G2 − G1 (two-level bootstrap):**
- w_I = 0.5: capped time −0.09 s [−0.63, 0.45], 3/4 seeds; detection +0.001 [−0.007, 0.009], 2/4.
- w_I = 1.0: +0.32 s [−0.26, 0.91], 0/4; detection −0.003 [−0.010, 0.005], 1/4.
- **No gain claim for either value.**

**Mode (secondary):** G1 13.13 ± 0.12; w_I = 0.5 13.10 ± 0.11 (−0.04 [−0.56, 0.48], 3/4); w_I = 1.0 13.34 ± 0.09 (+0.21 [−0.36, 0.76], 0/4).

**Duplicate-scan rate (the guide's G2 measure):** it rose rather than fell (G1 0.033; w_I = 0.5 0.038; w_I = 1.0 0.050), and coverage fell slightly (22.3 → 21.7/21.8). Crash 0 for all methods.

**Learning speed (training rollouts):** G2 reaches B1's detection rate (0.811, 10-update moving average) after 21–25 updates (w_I = 0.5) and 23–27 (w_I = 1.0), against 25–29 for G1. Training capped time at update 25 is 18.4–19.7 s vs 20.3–21.5 s for G1. Final training levels are similar (13.4–14.6 vs 13.6–13.8 s). Learning curves: `results/exp003/learning_curves.md`.

**PPO diagnostics:** mean KL 0.0042–0.0047, clip fraction 0.051–0.059, explained variance 0.98 at the end, entropy 2.19 → 0.35–0.39. Gate failures: none.

## Deviations
(none yet)

## Interpretation
1. **No measurable gain from individual difference credit on top of G1** at 2e6 survival-weighted joint steps. The intervals exclude effects larger than about 0.6 s in either direction for w_I = 0.5. G1 is already at 13.05 s with a duplicate rate of 0.033, so there is little blind-credit inefficiency left for G2 to remove on the standard task.
2. **The hypothesised mechanism did not appear.** Duplicate scans increased slightly with w_I. A plausible reason (untested): `D_i` splits credit on overlapping scans but still rewards each overlapping scan. Also, the expected-detection team reward in G1 already penalises redundant scans, because a redundant scan adds little to `q_t`.
3. G2 learns somewhat faster early in training (about 4 updates sooner to B1's detection level), which is consistent with sharper per-drone credit. The final policies are statistically indistinguishable. Exploratory.
4. Limitations: 4 seeds; standard task only (the benefit of individual credit might appear on the hard task or with more drones); one critic design (V(s, i)).

## Decision (pre-registered rule)
- Neither w_I meets the primary claim.
- w_I = 0.5 is better in mean with 3/4 seeds and no regression in detection or crash, so **G2 is inconclusive** by the rule. w_I = 1.0 points the wrong way (0/4).
- By the rule, the inconclusive result is reported and **the user is asked before G3 is stacked on it**. Recommendation: **do not stack G2**. G3 builds on G1, since G2 adds complexity (per-drone critic) with no measured benefit. G2 stays recorded as inconclusive.
- Resolved: the "ask the user" step was settled by D-017 (G2 not stacked; recorded as inconclusive).

## QA
Deferred review (D-016): **PASS WITH NOTES**, docs/qa/QA-EXP003-004-005-deferred-2026-11-30.md.
- Wording: G2 is **inconclusive** (no detectable gain; the w_I = 0.5 interval is −0.63 to +0.45 s), not a "null result". The redundant-scan explanation is untested.
- Duplicate-scan nuance: the guide's teammate-duplicate rate rose, but re-scans of recently scanned cells halved (0.153 → 0.08). "The mechanism did not appear" is too strong.
- 5 of QA's 18 G2 mutants survive the tests (QA checked those code sites by reading; they are correct). **Four additional G2 tests are required before G2 is revived or stacked.**
