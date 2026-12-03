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
### Seed 900 (runs/exp000/*_seed900, 500 validation missions x 5 radios; single training seed, no confidence intervals)

| ID | Mean KL | Mean clip fraction | Updates with clip in 0.05 to 0.3 | Explained variance, first 10 to last 10 updates | Entropy, first to last update | Sampled: capped s / detection | Mode: capped s / detection | Minutes |
|---|---|---|---|---|---|---|---|---|
| A | 0.0011 | 0.005 | 1 of 140 | 0.24 to 0.46 | 2.20 to 1.46 | 24.40 / 0.709 | 39.23 / 0.304 | 17.0 |
| B | 0.0033 | 0.021 | 0 of 150 | 0.24 to 0.49 | 2.19 to 1.47 | 22.51 / 0.742 | 27.16 / 0.549 | 17.8 |
| C | 0.0060 | 0.076 | 115 of 142 | 0.27 to 0.47 | 2.19 to 0.87 | 23.25 / 0.732 | 28.52 / 0.576 | 27.6 |
| D | 0.0015 | 0.009 | 3 of 141 | 0.17 to 0.46 | 2.19 to 1.51 | 22.77 / 0.759 | 36.46 / 0.362 | 16.9 |
| E | 0.0067 | 0.087 | 118 of 149 | 0.24 to 0.43 | 2.19 to 0.59 | 22.49 / 0.748 | 23.68 / 0.700 | 18.2 |

- All five have mean KL below 0.03 and beat 29.3 s, so the stop rule (point 5) is not triggered. The 29.3 s comes from 300 missions and these from 500, so it is not a like-for-like comparison.
- Best is E at 22.488 s. B (22.505 s, +0.017) and D (22.770 s, +0.282) are within 0.3 s; A and C are not.

### Selection under the rule
B and D each change one setting from A; E changes two, so it loses the tie. **The rule does not say how to separate B from D.** Choosing B because its time is lower is an interpretation made after seeing the numbers. Provisional selection: B.

### Conflict with Gate 4, noticed after seeing the results
The rule screened on KL only. Gate 4 also asks for a clip fraction of 0.05 to 0.3. B's mean is 0.021 and no update reached 0.05, so B is expected to miss that criterion; C and E meet it on average. This is an omission in the rule. The rule is not changed here: whether to keep B, or to accept a rule that includes the Gate 4 criteria (which would select E), is a question for the user.

### Plan for seed 901 (written before it runs)
B and A, as planned. **Addition not in the original plan: E**, only to inform the user's answer. Nothing in the rule uses it. Seed 901 does not re-select among B and D.

### Seed 901 (same 500 validation missions x 5 radios)

| ID | Mean KL | Mean clip fraction | Updates with clip in 0.05 to 0.3 | Entropy, first to last update | Sampled: capped s / detection | Mode: capped s / detection |
|---|---|---|---|---|---|---|
| A | 0.0010 | 0.004 | 0 of 139 | 2.20 to 1.51 | 24.21 / 0.763 | 43.74 / 0.184 |
| B | 0.0031 | 0.018 | 0 of 151 | 2.19 to 1.46 | 22.75 / 0.756 | 34.06 / 0.408 |
| E | 0.0062 | 0.081 | 113 of 149 | 2.20 to 0.59 | 21.56 / 0.763 | 22.56 / 0.721 |

## Interpretation
- Two seeds, no confidence intervals. B is faster than A on both seeds (1.9 and 1.5 s); detection is higher on 900 and slightly lower on 901.
- E against B: 0.02 s faster on 900 and 1.18 s on 901. E's mode actions are close to its sampled ones on both seeds; B's are much worse. E's clip fraction is in the Gate 4 band on average on both seeds; B's is not.
- E was run on 901 as an addition, so this is input to the user's choice, not a selection under the rule.
## Decision
- Provisional selection under the rule: B. Not final: the user decides between B and E (Gate 4 conflict above). Superseded by D-001: the user, after the QA, chose setting E.
## QA
- Pending (Gate 4). Superseded by D-001: after the QA, the user chose setting E (see EXP-001 QA for the Gate 4 verdict).
