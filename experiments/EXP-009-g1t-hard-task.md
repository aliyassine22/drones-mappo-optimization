# EXP-009: G1-T Time-Aligned Objective on the hard task

- Date / author: 2026-12-04, implementation agent. Written **before** any EXP-009 run.
- Parent: G1-T (EXP-008, PASS, D-018) for the method; G1 hard-task runs (EXP-004, commit 158a0e3) for the comparison.
- User approval: "run both" (2026-12-04, chat), D-020.

## Motivation
- G1-T beat G1 on the standard task by −0.48 s [−0.89, −0.07], 4/4 seeds (EXP-008).
- On the hard task, G1 only ties the best CEM-tuned scripted policy, and its training curve had not levelled off at 2e6 steps (last-50-update slope −1.5 to −2.7 s per 100 updates).
- Does the time-aligned objective transfer to the harder task?

## Hypothesis
G1-T reduces capped time relative to G1 on the hard task, as it does on the standard task.

## Change
**None in code.** The config `configs/g1t_time_aligned_hard.yaml` is G1-T (`g1t_time_aligned.yaml`) with `difficulty: hard`. It differs from the comparison parent `g1_expected_detection_hard.yaml` only in:
- `gamma` (1.0);
- the `reward.time_aligned` flag;
- `time_cost` (0.01, the default in both).

This is tested in `tests/test_g1t_hard_and_ablation.py`.

## Validity of the cross-commit comparison
- The parent runs (G1 hard) and the hard scripted references were made at commit 158a0e3.
- The current code reproduces hard-task G1 at 158a0e3 bit for bit. The golden fingerprint is `tests/data/g1_hard_cpu_fingerprint_158a0e3.json`, produced on CPU from a clean `git archive` of 158a0e3 and identical at HEAD. It is registered in `compare.GOLDEN_PARENTS`.
- The comparison uses `--parent-commit 158a0e3`.

## Fixed setup
Same as EXP-004 G1 hard:
- setting E, `difficulty: hard`, seeds 0–3;
- 2e6 survival-weighted joint steps;
- validation split (1000 missions × 5 radios);
- `final.pt`, sampled actions primary, mode secondary;
- Modal T4.

## Decision rule (pre-registered)
- **Primary:** capped time G1-T hard − G1 hard, two-level bootstrap, sampled actions.
  - **Transfers:** the 95% interval is below zero and 4/4 seeds agree.
  - **Worse on the hard task:** the interval is above zero.
  - Otherwise **inconclusive**. Report it; G1-T stays the parent on the standard task either way.
- **Secondary (descriptive):**
  - detection;
  - mode actions;
  - capped time by target distance from the report;
  - G1-T hard vs the best CEM-tuned scripted policy on the hard task (exploratory, not pre-registered as a claim);
  - PPO diagnostics (KL < 0.03, clip fraction band, entropy floor).

## What would count against the setup
NaNs, KL ≥ 0.03, entropy below 0.1 before half of training, or a checkpoint hash that differs from `done.json`.

## Results
(pending)
