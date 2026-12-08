# EXP-014: fine-tuned (F) vs rung-trained baselines (sampled actions; F seeds 0, 1, 2, 3, B4 seeds 0, 1, 2, 3; test_fast 600 missions x 5 radios)

| rung | F capped s (SD) | F det. | B4 capped s (SD) | B4 det. | CEM capped s | CEM det. | best untuned heuristic | F - B4 [95%, two-level] | F better / B4 better | F - CEM [95%, missions] | F better / CEM better |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4@48 m | 12.80 (0.22) | 0.972 | 16.19 (0.41) | 0.946 | 13.42 | 0.974 | 23.26 (b2_radio_greedy) | -3.38 [-4.15, -2.66] (4 seeds) | yes / no | -0.62 [-1.38, +0.14] (4 seeds) | no / no |
| 5@54 m | 13.15 (0.08) | 0.984 | 16.98 (0.28) | 0.959 | 12.95 | 0.985 | 23.86 (b2_greedy) | -3.83 [-4.53, -3.13] (4 seeds) | yes / no | +0.20 [-0.48, +0.85] (0 seeds) | no / no |
| 6@60 m | 13.28 (0.27) | 0.991 | 17.65 (0.53) | 0.975 | 13.21 | 0.995 | 24.47 (b2_greedy) | -4.38 [-5.17, -3.60] (4 seeds) | yes / no | +0.07 [-0.55, +0.67] (2 seeds) | no / no |
