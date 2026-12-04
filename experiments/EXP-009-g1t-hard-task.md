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

## Results (awaiting QA)
- Runs: Modal T4, commit f5d53ff (training and evaluation), seeds 0–3, 126–130 updates, wall time 24 min, about $1.30.
- Checkpoint sha256 equals `done.json` for 4/4 seeds.
- Parent G1 hard: the EXP-004 runs and hard scripted references (commit 158a0e3, golden parent).
- Comparison: `python -m eval.compare --root runs/exp009 --methods g1_hard g1t_hard --seeds 0 1 2 3 --baseline g1_hard --scripted runs/exp004/scripted --parent-commit 158a0e3…`.
- Tables: `results/exp009/` (`compare_sampled`, `compare_mode`, `distance_bins.md`, `raw_files_sha256.txt`).
- Distance bins: `python -m experiments.exp008_bins --root runs/exp009 --base g1_hard --new g1t_hard --difficulty hard --title "EXP-009: G1-T hard − G1 hard" --out results/exp009/distance_bins.md`.
- QA: PASS WITH NOTES (docs/qa/QA-EXP009-EXP010-2026-12-04.md); notes 2, 4, 5, 6 and 8 applied in this record.

| method (hard task) | capped time (s) | detection | duplicate rate | coverage |
|---|---|---|---|---|
| G1 Expected-Detection Reward | 26.33 ± 0.28 | 0.730 ± 0.005 | 0.112 | 39.8 |
| G1-T Time-Aligned Objective | 26.71 ± 0.45 | 0.689 ± 0.011 | 0.136 | 38.0 |
| best CEM-tuned scripted (miss-likelihood / transit) | 26.43 / 26.44 | 0.746 / 0.753 | – | – |

**Primary:**
- **G1-T hard − G1 hard = +0.38 s [−0.43, +1.21], 1/4 seeds → inconclusive**: no detectable difference, and the point estimate is in the wrong direction.
- Mode actions: +0.18 s [−0.60, +0.92], 1/4.

**Secondary (descriptive):**
- Detection: −0.040 [−0.060, −0.022] (0/4 seeds favour G1-T). G1-T finds fewer targets.
- By target distance from the report. This is post hoc: the bins were pre-registered as descriptive only. Mission-level bootstrap, ignoring seed variance (`distance_bins.md`):

| distance | n | G1 | G1-T | difference [95%] | detection difference |
|---|---|---|---|---|---|
| 0–4 m | 98 | 16.90 | 17.17 | +0.26 [−1.90, +2.41] | −0.018 [−0.053, +0.017] |
| 4–8 m | 220 | 19.17 | 18.27 | −0.90 [−2.18, +0.37] | −0.017 [−0.041, +0.006] |
| 8–12 m | 304 | 22.79 | 23.06 | +0.27 [−0.66, +1.22] | −0.038 [−0.060, −0.017] |
| ≥ 12 m | 378 | 35.78 | 37.03 | +1.25 [+0.49, +2.00] | −0.062 [−0.083, −0.040] |
| edge (< 5 m) | 246 | 32.91 | 33.47 | +0.56 [−0.26, +1.39] | −0.062 [−0.087, −0.037] |

- **Training was not finished for either method**, from the last 50 updates:

| | G1 | G1-T |
|---|---|---|
| slope (s per 100 updates) | −1.5 to −2.7 | −0.7 to −4.0 (3/4 seeds steeper than any G1 seed) |
| final entropy | 0.56–0.62 | 0.75–0.80 |

  G1-T is the less converged of the two at the same 2e6-step budget.
- **PPO diagnostics:**
  - KL is 0.0038–0.0043.
  - The mean clip fraction is 0.039–0.047, just below the 0.05 band edge on 4/4 seeds. G1 hard seed 0 was also at 0.047.
  - Explained variance is 0.99–1.00.
  - No NaNs, and no entropy collapse.
- **Vs CEM (exploratory):** G1-T hard is within about 0.3 s of the best CEM-tuned policy, the same tie as G1.

## Interpretation
- **The EXP-008 gain was not shown to transfer to the hard task at 2e6 steps:** +0.38 s [−0.43, +1.21], 1/4 seeds (inconclusive). The point estimate favours G1.
- **The far-target cost seen in EXP-008 looks larger here** (post hoc, mission-level). On the standard task, G1-T detected fewer far targets (−0.029); on the hard task, far targets are 38% of missions (17% on the standard task) and G1-T loses 1.25 s and 6 points of detection on them. Its small mid-range gain (4–8 m, −0.90 s, interval includes 0) does not make up for it.
- **A plausible reading (untested):**
  - G1-T's reward is a constant time cost, so the detection probability reaches the learner only through the survival discount.
  - When detection is rare (hard task: smaller scans, noisier report), that signal is weak, and the policy converges more slowly (higher entropy, steeper slopes).
  - It also under-invests in long, low-probability searches toward far targets.
  - G1's reward q_t pays for every bit of probability mass scanned, including far mass.
- **Not tested:** whether G1-T would catch up with more training. Both curves are still falling.

## Decision
- **Inconclusive by the pre-registered rule.**
- G1-T stays the parent on the standard task (EXP-008).
- **G1 remains the reference on the hard task.**
- Wording for the paper: "not shown to transfer at 2e6 steps (inconclusive)". The low clip fraction and the "not converged" caveat stay attached to every hard-task G1-T statement.
