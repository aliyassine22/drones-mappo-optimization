# EXP-012 transfer vs best scripted reference (sampled actions, seeds 0, 1, 2, 3; validation 1000 missions x 5 radios)

| rung (drones @ map) | Sweep | Greedy | Radio-aware Greedy | best | arm | learned capped s (seed SD) | detection | learned - best [95%] | seeds better | transfers |
|---|---|---|---|---|---|---|---|---|---|---|
| 4@48 m | 29.05 | 22.73 | 21.92 | b2_radio_greedy | Z (g1t_sf) | 12.83 (0.24) | 0.973 | -9.09 [-10.12, -8.05] | 4/4 | yes |
| 4@48 m | 29.05 | 22.73 | 21.92 | b2_radio_greedy | F (g1t_sf_ft) | 12.60 (0.08) | 0.975 | -9.32 [-10.35, -8.29] | 4/4 | yes |
| 5@54 m | 30.70 | 22.79 | 22.69 | b2_radio_greedy | Z (g1t_sf) | 13.33 (0.35) | 0.982 | -9.35 [-10.47, -8.22] | 4/4 | yes |
| 5@54 m | 30.70 | 22.79 | 22.69 | b2_radio_greedy | F (g1t_sf_ft) | 12.47 (0.19) | 0.986 | -10.22 [-11.35, -9.10] | 4/4 | yes |
| 6@60 m | 33.51 | 23.86 | 24.40 | b2_greedy | Z (g1t_sf) | 14.40 (0.67) | 0.984 | -9.46 [-10.83, -8.15] | 4/4 | yes |
| 6@60 m | 33.51 | 23.86 | 24.40 | b2_greedy | F (g1t_sf_ft) | 13.21 (0.23) | 0.990 | -10.65 [-12.03, -9.36] | 4/4 | yes |
