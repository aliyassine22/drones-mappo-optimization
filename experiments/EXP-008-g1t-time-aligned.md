# EXP-008: G1-T time-aligned objective (new increment on top of G1)

- Date / author: 2026-11-30, implementation agent. Written **before** any G1-T run.
- Parent: G1 Expected-Detection Reward (EXP-002, PASS). User request: try a modification for further gains.

## Motivation (analysis of the existing G1 evaluations, done before this plan)
G1's remaining capped time is concentrated in the tail:
- targets ≥ 12 m from the report (17% of missions): 24.5 s, detection 0.824;
- targets < 5 m from the area edge (12%): 22.5 s;
- missed targets contribute 2.14 of G1's 13.05 s.

G1 maximizes a *discounted* return (γ = 0.995), which values a late detection less than an early one. The evaluation metric (capped time) is linear in time, so the training objective may under-invest in far or edge targets.

## Hypothesis
Making the training objective equal to the evaluation metric reduces capped time, mainly on far and edge targets, without hurting near targets.

## Change (one change, flag `reward.time_aligned`, default off; requires G1)
- Reward `r_t = −c` on every running step (c = `time_cost` = 0.01; crash: −c − 1).
- G1's survival discount `(1 − q_t)` with **γ = 1** (config `gamma: 1.0`); q enters only through the discount.
- Survival-weighted losses and the survival-weighted budget as in G1.
- Identity (tested): the expected return is −c·Σ_t s_t = −c·E[steps until detection or the horizon], proportional to the capped time.
- Note: γ and the reward both change (both are part of "aligning the objective"); the config differs from G1 only in `gamma`, `time_cost` and the flag.

## Fixed setup
Same as EXP-002: setting E, standard task, seeds 0–3, 2e6 survival-weighted joint steps, validation (1000 × 5 radios), sampled primary, mode secondary, T4.

## Decision rule (pre-registered)
- Primary: capped time G1-T − G1 (two-level bootstrap). **Keep** if the 95% interval is below zero and 4/4 seeds agree. **Drop** if it is above zero. Otherwise **inconclusive**: report, and ask the user.
- Secondary (descriptive): detection; capped time by target-distance bin (0–4, 4–8, 8–12, ≥ 12 m) and for edge targets; duplicate rate.

## Results (QA pending)
G1-T runs: Modal T4, commit a44b784 (training and evaluation), seeds 0–3, 252–257 updates, 46.5 min, about $2.50. Parent G1: EXP-002 runs (515a5b0). Scripted: b3bd823. Compared with `--parent-commit 515a5b0 b3bd823` (G1 golden fingerprint unchanged at a44b784). Tables: `results/exp008/`.

| method | capped time (s) | detection | duplicate rate | coverage |
|---|---|---|---|---|
| G1 Expected-Detection Reward | 13.05 ± 0.11 | 0.957 ± 0.003 | 0.033 | 22.3 |
| **G1-T Time-Aligned Objective** | **12.56 ± 0.23** | 0.954 ± 0.003 | 0.028 | 21.1 |

- **G1-T − G1 (sampled): −0.48 s [−0.89, −0.07], 4/4 seeds → gain claim.** Detection −0.003 [−0.010, 0.004], 1/4 (no change).
- Mode actions: −0.59 s [−1.02, −0.15], 4/4.
- PPO diagnostics: KL about 0.004, explained variance 0.98–0.99. g1t seed 2 has a mean clip fraction of 0.049 (band edge 0.05).

**Secondary (pre-registered, descriptive): G1-T − G1 by target distance from the report** (mission-level bootstrap):
| distance | n | G1 | G1-T | difference [95%] | detection G1 → G1-T |
|---|---|---|---|---|---|
| 0–4 m | 156 | 8.08 | 8.02 | −0.06 [−0.53, +0.43] | 0.993 → 0.992 |
| 4–8 m | 350 | 9.87 | 9.07 | **−0.80 [−1.24, −0.37]** | 0.987 → 0.989 |
| 8–12 m | 323 | 12.82 | 12.09 | **−0.74 [−1.22, −0.23]** | 0.978 → 0.981 |
| ≥ 12 m | 171 | 24.50 | 24.77 | +0.27 [−0.66, +1.23] | 0.824 → 0.795 |
| near edge (< 5 m) | 124 | 22.46 | 22.30 | −0.16 [−0.91, +0.56] | |

## Interpretation
- Aligning the training objective with the evaluation metric (no time discount, a per-step time cost) gives a further, consistent gain over G1: about 0.5 s, about 4%, 4/4 seeds.
- **The pre-registered mechanism is not supported.** The gain comes from mid-range targets (4–12 m), not from the far tail (≥ 12 m), which does not improve and whose detection dips slightly. A plausible reading (untested): without discounting, the policy stops favouring early, high-probability scans over efficient coverage of the near-to-mid region, while the far tail is limited by the 50 s horizon and search geometry rather than by the objective.
- Two things changed together (γ = 1 and the reward form), as pre-registered: "aligning the objective" requires both. Separating them is a follow-up if needed.

## Decision
**Keep G1-T** (the pre-registered primary claim holds). G1-T becomes the new parent for later increments, pending QA. Reference: 12.56 ± 0.23 s, detection 0.954 (validation, sampled, seeds 0–3).

## QA
(pending)
