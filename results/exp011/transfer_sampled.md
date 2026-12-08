# EXP-011 transfer: g1t_noid trained with 3 drones (sampled actions, seeds 0, 1, 2, 3; validation 1000 missions x 5 radios)

| drones | learned capped s (seed SD) | detection | Sweep | Greedy | Radio-aware Greedy | best reference | learned - best [95%] | seeds better | transfers (H2) |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 18.29 (0.41) | 0.891 | 34.74 | 26.05 | 25.74 | b2_radio_greedy | -7.45 [-8.50, -6.39] | 4/4 | yes |
| 4 | 12.15 (0.22) | 0.966 | 22.60 | 19.33 | 19.14 | b2_radio_greedy | -6.99 [-7.85, -6.17] | 4/4 | yes |
| 5 | 11.27 (0.29) | 0.977 | 19.07 | 17.05 | 16.98 | b2_radio_greedy | -5.71 [-6.57, -4.87] | 4/4 | yes |
| 6 | 10.09 (0.25) | 0.983 | 16.52 | 15.58 | 15.93 | b2_greedy | -5.49 [-6.42, -4.55] | 4/4 | yes |
