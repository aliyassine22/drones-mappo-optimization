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
(to be filled)

## Deviations
(none yet)

## Interpretation / Decision / QA
(to be filled)
