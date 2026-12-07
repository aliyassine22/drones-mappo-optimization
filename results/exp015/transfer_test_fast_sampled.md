# EXP-012 transfer vs best scripted reference (sampled actions, seeds 0, 1, 2, 3; test_fast 600 missions x 5 radios)

| rung (drones @ map) | Sweep | Greedy | Radio-aware Greedy | best | arm | learned capped s (seed SD) | detection | learned - best [95%] | seeds better | transfers |
|---|---|---|---|---|---|---|---|---|---|---|
| 4@48 m | 28.57 | 23.41 | 23.26 | b2_radio_greedy | Z (g1t_sf) | 13.05 (0.20) | 0.970 | -10.21 [-11.58, -8.86] | 4/4 | yes |
| 4@48 m | 28.57 | 23.41 | 23.26 | b2_radio_greedy | F (g1t_sf_ft) | 12.80 (0.22) | 0.972 | -10.46 [-11.85, -9.12] | 4/4 | yes |
| 5@54 m | 30.73 | 23.86 | 23.94 | b2_greedy | Z (g1t_sf) | 13.71 (0.44) | 0.981 | -10.15 [-11.76, -8.58] | 4/4 | yes |
| 5@54 m | 30.73 | 23.86 | 23.94 | b2_greedy | F (g1t_sf_ft) | 13.15 (0.08) | 0.984 | -10.71 [-12.34, -9.12] | 4/4 | yes |
| 6@60 m | 33.25 | 24.47 | 24.87 | b2_greedy | Z (g1t_sf) | 14.66 (0.72) | 0.984 | -9.80 [-11.55, -8.07] | 4/4 | yes |
| 6@60 m | 33.25 | 24.47 | 24.87 | b2_greedy | F (g1t_sf_ft) | 13.28 (0.27) | 0.991 | -11.19 [-12.97, -9.46] | 4/4 | yes |
