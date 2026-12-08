# EXP-012 transfer vs best scripted reference (mode actions, seeds 0, 1, 2, 3; test_fast 600 missions x 5 radios)

| rung (drones @ map) | Sweep | Greedy | Radio-aware Greedy | best | arm | learned capped s (seed SD) | detection | learned - best [95%] | seeds better | transfers |
|---|---|---|---|---|---|---|---|---|---|---|
| 4@48 m | 28.57 | 23.41 | 23.26 | b2_radio_greedy | Z (g1t_sf) | 12.87 (0.16) | 0.973 | -10.39 [-11.78, -9.07] | 4/4 | yes |
| 4@48 m | 28.57 | 23.41 | 23.26 | b2_radio_greedy | F (g1t_sf_ft) | 12.79 (0.11) | 0.972 | -10.47 [-11.87, -9.14] | 4/4 | yes |
| 5@54 m | 30.73 | 23.86 | 23.94 | b2_greedy | Z (g1t_sf) | 13.54 (0.56) | 0.982 | -10.32 [-11.92, -8.73] | 4/4 | yes |
| 5@54 m | 30.73 | 23.86 | 23.94 | b2_greedy | F (g1t_sf_ft) | 13.11 (0.22) | 0.984 | -10.76 [-12.37, -9.17] | 4/4 | yes |
| 6@60 m | 33.25 | 24.47 | 24.87 | b2_greedy | Z (g1t_sf) | 14.66 (0.63) | 0.980 | -9.80 [-11.56, -8.06] | 4/4 | yes |
| 6@60 m | 33.25 | 24.47 | 24.87 | b2_greedy | F (g1t_sf_ft) | 13.27 (0.14) | 0.990 | -11.20 [-12.95, -9.47] | 4/4 | yes |
