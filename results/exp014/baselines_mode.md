# EXP-014: fine-tuned (F) vs rung-trained baselines (mode actions; F seeds 0, 1, 2, 3, B4 seeds 0, 1, 2, 3; validation 1000 missions x 5 radios)

| rung | F capped s (SD) | F det. | B4 capped s (SD) | B4 det. | CEM capped s | CEM det. | best untuned heuristic | F - B4 [95%, two-level] | F better / B4 better | F - CEM [95%, missions] | F better / CEM better |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4@48 m | 12.49 (0.12) | 0.975 | 14.96 (0.22) | 0.952 | 13.44 | 0.977 | 21.92 (b2_radio_greedy) | -2.47 [-2.95, -2.00] (4 seeds) | yes / no | -0.95 [-1.54, -0.36] (4 seeds) | yes / no |
| 5@54 m | 12.39 (0.12) | 0.986 | 15.73 (0.50) | 0.957 | 12.90 | 0.988 | 22.69 (b2_radio_greedy) | -3.33 [-4.00, -2.69] (4 seeds) | yes / no | -0.51 [-1.06, +0.03] (4 seeds) | no / no |
| 6@60 m | 13.18 (0.16) | 0.990 | 16.38 (1.10) | 0.977 | 13.31 | 0.993 | 23.86 (b2_greedy) | -3.20 [-4.28, -2.22] (4 seeds) | yes / no | -0.13 [-0.65, +0.39] (3 seeds) | no / no |
