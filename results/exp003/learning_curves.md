# Learning curves (training rollouts, not evaluation)

Training capped time (s) = moving average over 10 updates of the per-update training-rollout mean. Slope = least-squares slope of the raw per-update value over the last 50 updates. Negative slope = still improving.

| run | updates | time @25 | time @50 | time @100 | time end | drop after u50 | slope last 50 (s / 100 updates) | found end |
|---|---|---|---|---|---|---|---|---|
| g1/seed0 | 249 | 21.53 | 15.94 | 14.62 | 13.73 | 2.21 | +0.33 | 0.950 |
| g1/seed1 | 247 | 21.27 | 16.68 | 14.89 | 13.61 | 3.08 | -0.11 | 0.948 |
| g1/seed2 | 249 | 20.32 | 16.66 | 14.58 | 13.79 | 2.87 | -0.24 | 0.951 |
| g1/seed3 | 250 | 20.43 | 15.99 | 14.87 | 13.81 | 2.17 | -0.20 | 0.950 |
| g2_wi05/seed0 | 255 | 19.61 | 15.32 | 14.77 | 14.02 | 1.30 | +0.67 | 0.943 |
| g2_wi05/seed1 | 255 | 18.99 | 14.86 | 14.27 | 13.76 | 1.09 | +0.90 | 0.949 |
| g2_wi05/seed2 | 259 | 18.43 | 14.90 | 14.20 | 13.44 | 1.46 | -0.34 | 0.955 |
| g2_wi05/seed3 | 255 | 19.11 | 14.97 | 14.45 | 14.12 | 0.85 | +0.38 | 0.945 |
| g2_wi10/seed0 | 254 | 19.68 | 15.44 | 14.66 | 13.91 | 1.53 | +0.69 | 0.948 |
| g2_wi10/seed1 | 256 | 18.54 | 15.15 | 14.60 | 13.95 | 1.20 | +0.94 | 0.951 |
| g2_wi10/seed2 | 255 | 18.71 | 15.23 | 14.33 | 13.95 | 1.28 | +0.44 | 0.948 |
| g2_wi10/seed3 | 251 | 19.09 | 14.92 | 14.65 | 14.59 | 0.33 | +1.35 | 0.945 |
