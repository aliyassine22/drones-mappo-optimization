# EXP-012 analysis (validation, 1000 missions x 5 radios, seeds 0-3)

Evaluation commits: ece72523458928bdd8887273b92b8fd3021892c9

## Per seed (sampled actions)

| arm / send rule | capped time (s) per seed | mean | bytes per mission (mean) | detection |
|---|---|---|---|---|
| g1t_priv / sampled | 8.33, 8.43, 8.34, 8.40 | 8.38 | 1246 | 0.995 |
| g3a_priv / sampled | 8.46, 8.50, 8.33, 8.38 | 8.42 | 1083 | 0.994 |
| g3a_priv / sampled_always | 8.33, 8.55, 8.26, 8.44 | 8.39 | 1235 | 0.994 |
| g3a_priv / sampled_never | 10.60, 10.85, 10.40, 10.58 | 10.61 | 0 | 0.987 |
| g3_priv / sampled | 8.60, 8.51, 8.56, 8.62 | 8.57 | 807 | 0.993 |
| g3_priv / sampled_always | 8.58, 8.48, 8.43, 8.72 | 8.55 | 1304 | 0.994 |
| g3_priv / sampled_never | 10.60, 10.32, 10.01, 10.56 | 10.37 | 0 | 0.991 |

## Pre-registered decision

- (a) non-inferiority, G3 - parent capped time: +0.20 s [+0.04, +0.36], 0/4 seeds; upper end > +0.30 s -> fails
- (b) bytes, G3 - parent: -439 bytes [-523, -360], 4/4 seeds (claim) -> claim
- **Decision by the rule: DROP**

## Credit attribution and other comparisons (sampled unless noted)

- G3a - parent, time: +0.04 s [-0.12, +0.20], 1/4 seeds
- G3a - parent, bytes: -163 bytes [-215, -111], 4/4 seeds (claim)
- G3 - G3a, time: +0.16 s [-0.01, +0.32], 0/4 seeds
- G3 - G3a, bytes: -277 bytes [-350, -206], 4/4 seeds (claim)
- G3 - parent, time (mode actions): +0.23 s [+0.07, +0.39], 0/4 seeds
- G3a learned send - always-send, time: +0.02 s [-0.17, +0.20], 2/4 seeds
- G3a learned send - always-send, bytes: -151 bytes [-208, -96], 4/4 seeds (claim)
- G3a never-send - always-send, time (value of communication): +2.21 s [+1.84, +2.60], 0/4 seeds
- G3 learned send - always-send, time: +0.02 s [-0.15, +0.19], 1/4 seeds
- G3 learned send - always-send, bytes: -498 bytes [-591, -413], 4/4 seeds (claim)
- G3 never-send - always-send, time (value of communication): +1.82 s [+1.42, +2.23], 0/4 seeds

Controls (always/never) are not part of the decision rule (EXP-012 item 5).
Seeds of different arms are independent; the bootstrap does not pair them.
