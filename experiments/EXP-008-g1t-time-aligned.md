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

## Results / Interpretation / Decision / QA
(to be filled)
