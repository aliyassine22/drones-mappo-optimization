# EXP-000: B4 pilot, input scaling fix and one-time hyperparameter choice

- Date / author / git commit: 2026-11-24, implementation agent, commit recorded below
- Increment: baseline (preparation for B4 to B7; not a research comparison)
- Hypothesis: B4 with default settings is undertrained because it makes few gradient steps (5 per rollout of about 22,000 samples), and the first pilot also ignored its belief input because of its scale.
- Config: configs/b4_mappo.yaml plus the changes listed per candidate. Parent: the default settings of guide section 12.
- Seeds: training seeds 900 (and 901 for the selected candidate and the default), which are pilot-only and are not used for the five final seeds. Evaluation: validation split, missions 20,000,000 to 20,000,499, all five radio conditions, sampled and mode actions both reported.
- Budget: 2e6 joint steps per run, standard task, local RTX 3050 Ti.

## Fixed before running
1. The input scaling (log1p(196 p) on belief channels, OQ-17) is part of every candidate. It is not tuned.
2. Candidates (guide OQ-1 allows one tuning on validation, then the same setting for all methods):

| ID | Minibatches | Epochs | Learning rate |
|---|---|---|---|
| A | 1 | 5 | 3e-4 (guide default) |
| B | 4 | 5 | 3e-4 |
| C | 4 | 10 | 3e-4 |
| D | 1 | 5 | 1e-3 |
| E | 4 | 5 | 1e-3 |

3. Selection rule: among candidates whose mean approx-KL over all updates is below 0.03 (Gate 4), the lowest mean capped time on the validation missions, averaged over the five radios, using sampled actions. Ties within 0.3 s go to the simpler setting (fewer changes from A). Sampled actions are used here because they match the training objective; OQ-15 is decided for all methods after this run and before any test split is touched.
4. The selected setting is applied unchanged to B4 to B7 and to the later increments.
5. What would count against it: if no candidate reaches a mean capped time better than the first pilot's 29.3 s, the problem is not the update size and I stop and investigate.

## First pilot (before this record; default settings, no input scaling)
- 121 updates, 2.02e6 steps, 16.4 minutes on the local GPU.
- Training detection 0.34 (updates 1 to 12) to 0.62 (updates 109 to 120). Mean KL 0.0009, mean clip fraction 0.005 (maximum 0.046), explained variance up to 0.48, entropy 2.12 to 1.66.
- Validation, first 300 missions: mode actions detection 0.130, capped time 45.7 s (drones do not move); sampled detection 0.576, 29.3 s, crash 0.003. Results were identical to three decimals across four radio conditions.
- For comparison on the first 200 validation missions (not the same set, not a claim): sector sweep detection 0.770, 28.9 s; radio-aware greedy 0.779, 21.8 s; lookahead 0.929, 15.1 s; miss-likelihood 0.938, 15.2 s.
- Diagnosis: replacing the belief channel by that of another mission changed the action distribution by 0.0024 total variation on average (recency 0.042, time 0.059). The belief channel has standard deviation 0.008 against 0.07 to 0.14 for the others.

## Results
- Pending.
## Interpretation
- Pending.
## Decision
- Pending.
## QA
- Pending (Gate 4).
