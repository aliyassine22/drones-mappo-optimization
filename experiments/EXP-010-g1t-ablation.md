# EXP-010: G1-T ablation (which change gives the gain: γ = 1, or the time cost?)

- Date / author: 2026-12-04, implementation agent. Written **before** any EXP-010 run.
- Parents: G1 (EXP-002, commit 515a5b0) and G1-T (EXP-008, commit a44b784); both are golden parents.
- User approval: "run both" (2026-12-04, chat), D-020.

## Motivation
G1-T changed two things at once relative to G1, and EXP-008 attributes its −0.48 s gain to both together:
1. the discount γ went from 0.995 to 1;
2. the reward went from q_t − c to a per-step time cost −c.

This experiment separates them. It is an ablation, not a new increment: G1-T stays the method whatever the result.

## Arms (configuration only, no code change)
| label | config | reward | γ | expected return |
|---|---|---|---|---|
| G1 (parent) | `g1_expected_detection.yaml` | q_t − c | 0.995 | Σ γ^t s_t (q_t − c) |
| **A: no time discount only** | `g1_gamma1.yaml` | q_t − c | **1.0** | P(found) − c·E[steps] |
| **B: time cost only** | `g1t_gamma0995.yaml` | **−c per running step** | 0.995 | −c Σ γ^t s_t |
| G1-T (parent) | `g1t_time_aligned.yaml` | −c per running step | 1.0 | −c·E[steps] (the metric) |

- Each arm differs from its parent in exactly one config key; this is tested.
- The expected-return identities for both arms are unit-tested in `tests/test_g1t_hard_and_ablation.py`.
- Only G1-T optimises exactly the evaluation metric. Arm A still values detection probability (P(found)) separately from time. Arm B still discounts.

## Fixed setup
Same as EXP-008:
- setting E, standard task, seeds 0–3;
- 2e6 survival-weighted joint steps;
- validation split (1000 × 5 radios);
- sampled actions primary, mode secondary;
- Modal T4.

## Comparisons (pre-registered)
Two-level bootstrap, sampled actions, capped time. There are two comparison runs, because each comparison has one parent:
- vs G1 (`--parent-commit 515a5b0 b3bd823`): A − G1, B − G1.
- vs G1-T (`--parent-commit a44b784 b3bd823`): A − G1-T, B − G1-T.

## Interpretation rule (pre-registered)
- An arm **helps alone** if its difference vs G1 has a 95% interval below zero and 4/4 seeds agree.
- An arm **is detectably worse than G1-T** if its difference vs G1-T has an interval above zero and 4/4 seeds agree.
- How the outcomes are read:
  - **One arm explains the gain:** that arm helps alone and is not detectably worse than G1-T, while the other arm does not help alone.
  - **Both needed:** neither arm helps alone.
  - **Either suffices:** both arms help alone and neither is detectably worse than G1-T.
  - Any other pattern is reported as is, without a single attribution.
- "Not detectably worse" is **not** equivalence. The G1-T − G1 gain is about 0.5 s, so the power to separate the arms is limited. Wording will follow the intervals.
- There are four contrasts, with no multiplicity correction. Anything beyond the rule above is descriptive.
- **Secondary (descriptive):**
  - detection;
  - capped time by distance bin (the EXP-008 bins: G1-T's gain was at 4–12 m, with a possible far-target detection cost);
  - mode actions;
  - PPO diagnostics.

## What would count against the setup
- NaNs, KL ≥ 0.03, or a checkpoint hash that differs from `done.json`.
- Arm A's γ = 1 is new for the q − c reward; if its training is unstable (KL, value loss), report that instead of a comparison.

## Results (awaiting QA)
- Runs: Modal T4, commit f5d53ff, seeds 0–3, 8 runs in one app, wall time 45 min, about $4.85.
- Checkpoint sha256 equals `done.json` for 8/8 runs. Seed 3 of arm B was first downloaded truncated; it was re-downloaded and then matched.
- Parents: G1 (EXP-002 runs, 515a5b0), G1-T (EXP-008 runs, a44b784), scripted b3bd823.
- Tables: `results/exp010/vs_g1_{sampled,mode}`, `results/exp010/vs_g1t_{sampled,mode}`, `results/exp010/bins_*.md`, `raw_files_sha256.txt`.
- Distance bins: `python -m experiments.exp008_bins --root runs/exp010` with the following arguments:
  - `--base g1 --new g1t_gamma0995 --title "EXP-010: time cost only − G1" --out results/exp010/bins_timecost_vs_g1.md`;
  - `--base g1t --new g1t_gamma0995 --title "EXP-010: time cost only − G1-T" --out results/exp010/bins_timecost_vs_g1t.md`;
  - `--base g1 --new g1_gamma1 --title "EXP-010: gamma 1 only − G1" --out results/exp010/bins_gamma1_vs_g1.md`.
- The four comparison manifests record a dirty working tree at f5d53ff: untracked presentation files and the not-yet-committed record text. QA re-ran all comparisons and the `table.md` outputs are byte-identical.
- QA: PASS WITH NOTES (docs/qa/QA-EXP009-EXP010-2026-12-04.md); notes 1, 3, 5, 6 and 7 applied in this record.

| method (standard task) | capped time (s) | detection | duplicate rate | coverage | updates |
|---|---|---|---|---|---|
| G1 (γ 0.995, reward q − c) | 13.05 ± 0.11 | 0.957 | 0.033 | 22.3 | 247–250 |
| **A: γ = 1 only** (reward q − c) | 14.05 ± 0.24 | 0.952 | 0.050 | 23.8 | 228–241 |
| **B: time cost only** (γ 0.995, reward −c) | **12.51 ± 0.16** | 0.955 | 0.026 | 21.0 | 249–257 |
| G1-T (γ 1, reward −c) | 12.56 ± 0.23 | 0.954 | 0.028 | 21.1 | 245–257 |

**Pre-registered contrasts** (sampled actions, capped time, two-level bootstrap; "seeds agreeing" counts seeds on the improving side):

| contrast | difference [95%] | seeds agreeing | reading |
|---|---|---|---|
| A − G1 | **+1.01 [+0.54, +1.49]** | 0/4 | A does **not** help alone; it is worse than G1 on every seed |
| B − G1 | **−0.54 [−0.94, −0.13]** | **4/4** | B **helps alone** |
| A − G1-T | **+1.49 [+0.97, +2.01]** | 0/4 | A is detectably worse than G1-T |
| B − G1-T | −0.06 [−0.45, +0.34] | 2/4 | B is **not detectably worse** than G1-T |

- Mode actions give the same pattern:
  - A − G1 = +0.75 [+0.29, +1.22], 0/4;
  - B − G1 = −0.60 [−1.03, −0.18], 4/4;
  - A − G1-T = +1.34 [+0.83, +1.84], 0/4;
  - B − G1-T = −0.01 [−0.41, +0.39], 1/4.
- Detection does not differ in any contrast (all intervals include 0).

**Secondary, by target distance (descriptive, mission-level):**
- **B vs G1 mirrors G1-T vs G1** (EXP-008):
  - 4–8 m: −0.81 [−1.24, −0.39];
  - 8–12 m: −0.88 [−1.42, −0.34];
  - ≥ 12 m: +0.20 [−0.77, +1.24], with far-target detection −0.020 [−0.043, +0.002].
- **B vs G1-T:** no bin differs; every interval includes 0.
- **A vs G1** is slower in most bins:
  - 0–4 m: +0.94 [+0.31, +1.56];
  - 8–12 m: +1.89 [+1.36, +2.40];
  - edge: +2.09 [+1.34, +2.79].

**PPO diagnostics:**
- KL is 0.0042–0.0049, and explained variance 0.97–0.99. No NaNs and no entropy collapse.
- B seed 2 has a mean clip fraction of 0.049, at the band edge (as G1-T seed 2 had).
- Arm A is still improving over its last 50 updates (−0.8 to −1.8 s per 100 updates). G1, G1-T and B are about flat (−0.9 to +1.0).

## Interpretation (by the pre-registered rule)
- **Outcome: "one arm explains the gain".**
  - Arm B (the per-step time-cost reward, keeping γ = 0.995) helps alone (−0.54 s, 4/4) and is not detectably worse than G1-T.
  - Arm A (γ = 1 alone) does not help alone.
- **At 2e6 steps, the time-cost reward alone reproduces G1-T's gain over G1** (B − G1 = −0.54 s [−0.94, −0.13], 4/4).
- The extra effect of γ = 1 on top of the time cost is G1-T − B = +0.06 s [−0.34, +0.45]. It is not detected, but it cannot be ruled out either: the interval is about as wide as the whole gain.
- **Removing the discount alone was worse at 2e6 steps** (+1.01 s [+0.54, +1.49], 0/4). Arm A was still improving at the end of training. A plausible reading, not tested:
  - With γ = 1, G1's reward q_t − c with c = 0.001 makes the objective P(found) − 0.001·E[steps]. That is almost pure "find it before the 100-step horizon", with very little pressure to find it early.
  - In G1, the discount supplied that urgency. In G1-T, the time cost supplies it, so γ = 1 does no harm there.
  - Arm A was still improving at the end of training, so part of its deficit may be slower learning.
- **Consequence for the method description:** at this budget, G1-T's gain is attributed to the time-cost reward. G1-T's γ = 1 makes its expected return exactly the evaluation metric (−c·E[steps]); no measurable gain from it was detected.
- Arm B is a discounted variant of that identity: its return is −c Σ γ^t s_t.

## Decision
- **G1-T stays the method and the parent** (D-018). This is an ablation, so nothing is swapped.
- B is not detectably different from G1-T (−0.06 s [−0.45, +0.34], 2/4). This is not equivalence. B is not adopted, because that would be selection on the validation split.
- **The paper and docs will now state:** "At 2e6 steps, the per-step time-cost reward alone reproduces G1-T's gain (−0.54 s [−0.94, −0.13] vs G1, 4/4). The extra effect of γ = 1 on top of it (+0.06 s [−0.34, +0.45]) is not detected. γ = 1 alone was worse (+1.01 s [+0.54, +1.49], 0/4; still improving)."
