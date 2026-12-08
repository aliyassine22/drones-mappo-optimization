# EXP-014: fine-tuned (F) vs rung-trained baselines (sampled actions; F seeds 0, 1, 2, 3, B4 seeds 0, 1, 2, 3; validation 1000 missions x 5 radios)

| rung | F capped s (SD) | F det. | B4 capped s (SD) | B4 det. | CEM capped s | CEM det. | best untuned heuristic | F - B4 [95%, two-level] | F better / B4 better | F - CEM [95%, missions] | F better / CEM better |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4@48 m | 12.60 (0.08) | 0.975 | 15.74 (0.10) | 0.949 | 13.44 | 0.977 | 21.92 (b2_radio_greedy) | -3.14 [-3.62, -2.65] (4 seeds) | yes / no | -0.84 [-1.45, -0.24] (4 seeds) | yes / no |
| 5@54 m | 12.47 (0.19) | 0.986 | 16.53 (0.32) | 0.960 | 12.90 | 0.988 | 22.69 (b2_radio_greedy) | -4.07 [-4.68, -3.47] (4 seeds) | yes / no | -0.43 [-0.98, +0.09] (4 seeds) | no / no |
| 6@60 m | 13.21 (0.23) | 0.990 | 17.49 (0.51) | 0.974 | 13.31 | 0.993 | 23.86 (b2_greedy) | -4.27 [-4.95, -3.62] (4 seeds) | yes / no | -0.10 [-0.63, +0.42] (3 seeds) | no / no |
