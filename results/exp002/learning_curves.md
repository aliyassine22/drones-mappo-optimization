# Learning curves (training rollouts, not evaluation)

Training capped time (s) = moving average over 10 updates of the per-update training-rollout mean. Slope = least-squares slope of the raw per-update value over the last 50 updates. Negative slope = still improving.

| run | updates | time @25 | time @50 | time @100 | time end | drop after u50 | slope last 50 (s / 100 updates) | found end |
|---|---|---|---|---|---|---|---|---|
| b4/seed0 | 150 | 28.19 | 25.76 | 25.21 | 23.45 | 2.32 | -2.27 | 0.720 |
| b4/seed1 | 148 | 31.11 | 26.32 | 25.44 | 23.12 | 3.20 | -3.52 | 0.739 |
| b4/seed2 | 157 | 28.50 | 26.76 | 23.17 | 21.56 | 5.21 | -2.42 | 0.762 |
| b4/seed3 | 148 | 30.15 | 26.82 | 25.01 | 23.54 | 3.28 | -3.24 | 0.727 |
| g1/seed0 | 249 | 21.53 | 15.94 | 14.62 | 13.73 | 2.21 | +0.33 | 0.950 |
| g1/seed1 | 247 | 21.27 | 16.68 | 14.89 | 13.61 | 3.08 | -0.11 | 0.948 |
| g1/seed2 | 249 | 20.32 | 16.66 | 14.58 | 13.79 | 2.87 | -0.24 | 0.951 |
| g1/seed3 | 250 | 20.43 | 15.99 | 14.87 | 13.81 | 2.17 | -0.20 | 0.950 |
