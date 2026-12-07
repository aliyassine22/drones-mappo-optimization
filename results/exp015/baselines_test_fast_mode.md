# EXP-014: fine-tuned (F) vs rung-trained baselines (mode actions; F seeds 0, 1, 2, 3, B4 seeds 0, 1, 2, 3; test_fast 600 missions x 5 radios)

| rung | F capped s (SD) | F det. | B4 capped s (SD) | B4 det. | CEM capped s | CEM det. | best untuned heuristic | F - B4 [95%, two-level] | F better / B4 better | F - CEM [95%, missions] | F better / CEM better |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4@48 m | 12.79 (0.11) | 0.972 | 14.91 (0.20) | 0.947 | 13.42 | 0.974 | 23.26 (b2_radio_greedy) | -2.13 [-2.71, -1.55] (4 seeds) | yes / no | -0.63 [-1.38, +0.11] (4 seeds) | no / no |
| 5@54 m | 13.11 (0.22) | 0.984 | 16.52 (0.78) | 0.949 | 12.95 | 0.985 | 23.86 (b2_greedy) | -3.41 [-4.42, -2.52] (4 seeds) | yes / no | +0.15 [-0.49, +0.78] (1 seeds) | no / no |
| 6@60 m | 13.27 (0.14) | 0.990 | 16.65 (1.27) | 0.975 | 13.21 | 0.995 | 24.47 (b2_greedy) | -3.38 [-4.64, -2.21] (4 seeds) | yes / no | +0.06 [-0.58, +0.71] (2 seeds) | no / no |
