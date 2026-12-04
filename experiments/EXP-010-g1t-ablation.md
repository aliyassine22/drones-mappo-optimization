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

## Results
(pending)
