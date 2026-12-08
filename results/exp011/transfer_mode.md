# EXP-011 transfer: g1t_noid trained with 3 drones (mode actions, seeds 0, 1, 2, 3; validation 1000 missions x 5 radios)

| drones | learned capped s (seed SD) | detection | Sweep | Greedy | Radio-aware Greedy | best reference | learned - best [95%] | seeds better | transfers (H2) |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 18.54 (0.37) | 0.889 | 34.74 | 26.05 | 25.74 | b2_radio_greedy | -7.20 [-8.29, -6.14] | 4/4 | yes |
| 4 | 12.08 (0.12) | 0.966 | 22.60 | 19.33 | 19.14 | b2_radio_greedy | -7.06 [-7.91, -6.23] | 4/4 | yes |
| 5 | 11.27 (0.35) | 0.973 | 19.07 | 17.05 | 16.98 | b2_radio_greedy | -5.71 [-6.58, -4.86] | 4/4 | yes |
| 6 | 10.15 (0.27) | 0.982 | 16.52 | 15.58 | 15.93 | b2_greedy | -5.42 [-6.35, -4.48] | 4/4 | yes |
