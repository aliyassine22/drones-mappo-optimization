# EXP-007: Private reports — can communication matter?

- Date / author: 2026-11-30, implementation agent. Written **before** any evaluation of the variant (only a 20-mission local smoke is run by the implementer, marked as such; it is not a result).
- Commit: base fff77cd; the variant's commit is recorded in every evaluation header and manifest.
- Increment: task variant (prerequisite for G3 under D-017), no learning.
- Parent: EXP-001 / EXP-004 scripted references (standard and hard tasks), where radio `off` vs `reliable` changes B3 by at most ±0.15 s.

## Question
On the standard and hard tasks every drone gets the same public report, so the radio can only share scan records, and silencing it barely matters (EXP-004, D-017). If each drone instead gets its **own private noisy report**, shareable only over the lossy radio, does silencing the radio measurably hurt the strongest scripted references?

## Variant (`difficulty: private`, off by default)
- Identical to `standard` (scan radius 3.4 m, σ = 6.8 m, same target, drift, drift estimate and detector draws for the same seed), except for the report:
  - no public report; drone i gets r_i = x0 + N(0, σ² I), independent across drones (separate random stream, seed-derived), visible only to drone i;
  - a drone holds its report as one extra radio record and resends it every step on every up link (same links, slots and loss traces as scan records; +4 bytes per packet); a report already received is ignored.
- Beliefs: broad prior over x0 (the exact law of the standard generator's target position, clip(U([11,31]×[14,30]) + N(0, σ² I), 2, 40)), times one Gaussian likelihood N(r_j; x0, σ²) per known report. Global belief: all three reports. Drone i: its own report plus delivered ones.
- Scripted policies use only what each drone has: B2 Greedy its own report; B2r and B3 the mean of own and received reports (clipped to the public-report box [11,31]×[14,30], the input domain the policies were tuned on) wherever they used the public report or forecast.

## Fixed setup
- Validation split, all 1000 missions × 5 radio conditions (crossed design), fast physics.
- Policies: b1_sweep, b2_greedy, b2_radio_greedy, b3_transit, b3_lookahead, b3_miss_likelihood (default list of `eval.scripted_eval`), unchanged weights.
- Command (orchestrator, Modal CPU): `modal run cloud/modal_runs.py --exp exp007 --scripted-difficulty private`, then `python -m experiments.exp007_gate --scripted <dir with eval_validation_*.npz>`.

## Decision rule (pre-registered)
- Metric: capped time to first detection (s), misses at 50 s.
- For each of B2r, B3 transit, B3 lookahead, B3 miss-likelihood: Δ = mean over missions of (capped time with `off` − capped time with `reliable`), with a mission-level paired bootstrap 95% interval (`eval.bootstrap.paired_difference`, 10,000 resamples, seed 0).
- **Best B3 variant** = the B3 variant with the lowest mean capped time under `reliable`.
- **Communication matters** in the private variant iff, for the best B3 variant, Δ > 1.0 s **and** the 95% interval lies above zero. Otherwise record that communication cannot be shown to matter in this variant either.
- Reported, not part of the rule: Δ and intervals for the other policies, all five radio conditions, detection rate, bytes sent; comparison with the standard-task values of EXP-001 for the same missions.

## What would count against the setup
- Any change to standard or hard behaviour (golden fingerprints must match; tests).
- Global-belief calibration failing under the variant (test in `tests/test_private_reports.py`).
- A scripted policy reading another drone's undelivered report (leakage tests).

## Results (QA pending)
Full gate: Modal CPU, commit 1746619 (merge of the private-reports branch 03dd543 with the mismatch variants; standard/hard and both golden fingerprints unchanged). Validation split, all 1000 missions × 5 radios, scripted policies. Output of `python -m experiments.exp007_gate --scripted runs/exp007/scripted` (copied to `results/exp007/gate.txt`):

| policy | reliable | off | off − reliable [95% CI] |
|---|---|---|---|
| B2r Radio-aware Greedy | 12.88 s | 16.62 s | +3.73 [+2.93, +4.52] |
| B3 transit | 10.87 s | 15.35 s | +4.48 [+3.50, +5.44] |
| **B3 lookahead (best under reliable)** | **10.85 s** | **15.91 s** | **+5.07 [+4.08, +6.06]** |
| B3 miss-likelihood | 11.33 s | 15.39 s | +4.06 [+3.06, +5.05] |
| B1 Sweep / B2 Greedy (no radio use) | 27.59 / 19.24 | same | 0 (sanity) |

**Gate (pre-registered): communication matters: Δ = +5.07 s > 1.0 s, interval above zero.** The private-reports variant is a valid test bed for communication methods (G3 Communication Credit).

Local smoke, **not a result** (first 20 validation missions, uncommitted working tree, CPU): pipeline runs end to end; `experiments.exp007_gate --allow-partial` gives off − reliable: B2r +2.60 s [−2.98, +8.43], transit −2.68 [−7.78, +1.63], lookahead +3.73 [−1.25, +10.00], miss-likelihood +0.08 [−2.43, +2.80]. B1 and B2 are identical across radios, as they must be (they never use the radio).

## Interpretation / Decision / QA
(after the run and QA)
