# EXP-012 transfer vs best scripted reference (mode actions, seeds 0, 1, 2, 3; validation 1000 missions x 5 radios)

| rung (drones @ map) | Sweep | Greedy | Radio-aware Greedy | best | arm | learned capped s (seed SD) | detection | learned - best [95%] | seeds better | transfers |
|---|---|---|---|---|---|---|---|---|---|---|
| 4@48 m | 29.05 | 22.73 | 21.92 | b2_radio_greedy | Z (g1t_sf) | 12.81 (0.09) | 0.975 | -9.11 [-10.14, -8.07] | 4/4 | yes |
| 4@48 m | 29.05 | 22.73 | 21.92 | b2_radio_greedy | F (g1t_sf_ft) | 12.49 (0.12) | 0.975 | -9.43 [-10.45, -8.39] | 4/4 | yes |
| 5@54 m | 30.70 | 22.79 | 22.69 | b2_radio_greedy | Z (g1t_sf) | 13.00 (0.39) | 0.984 | -9.69 [-10.80, -8.54] | 4/4 | yes |
| 5@54 m | 30.70 | 22.79 | 22.69 | b2_radio_greedy | F (g1t_sf_ft) | 12.39 (0.12) | 0.986 | -10.29 [-11.42, -9.18] | 4/4 | yes |
| 6@60 m | 33.51 | 23.86 | 24.40 | b2_greedy | Z (g1t_sf) | 14.82 (0.76) | 0.976 | -9.04 [-10.40, -7.74] | 4/4 | yes |
| 6@60 m | 33.51 | 23.86 | 24.40 | b2_greedy | F (g1t_sf_ft) | 13.18 (0.16) | 0.990 | -10.68 [-12.06, -9.39] | 4/4 | yes |
