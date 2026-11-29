# Learning curves (training rollouts, not evaluation)

Training capped time (s) = moving average over 10 updates of the per-update training-rollout mean. Slope = least-squares slope of the raw per-update value over the last 50 updates. Negative slope = still improving.

| run | updates | time @25 | time @50 | time @100 | time end | drop after u50 | slope last 50 (s / 100 updates) | found end |
|---|---|---|---|---|---|---|---|---|
| b4_hard/seed0 | 101 | 40.11 | 38.60 | 37.04 | 36.95 | 1.65 | -3.68 | 0.410 |
| b4_hard/seed1 | 101 | 40.50 | 38.41 | 37.11 | 37.19 | 1.22 | -1.80 | 0.412 |
| b4_hard/seed2 | 103 | 38.35 | 37.52 | 37.36 | 37.00 | 0.52 | -0.81 | 0.424 |
| b4_hard/seed3 | 102 | 39.30 | 38.56 | 37.46 | 37.12 | 1.43 | -1.95 | 0.404 |
| g1_hard/seed0 | 129 | 34.41 | 30.17 | 28.13 | 27.20 | 2.97 | -1.48 | 0.713 |
| g1_hard/seed1 | 131 | 33.70 | 29.37 | 26.87 | 26.98 | 2.40 | -2.44 | 0.713 |
| g1_hard/seed2 | 132 | 33.31 | 29.07 | 27.66 | 26.79 | 2.27 | -2.06 | 0.711 |
| g1_hard/seed3 | 130 | 33.40 | 29.39 | 27.96 | 26.45 | 2.93 | -2.71 | 0.728 |
