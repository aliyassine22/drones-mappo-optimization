# Comparison (validation 20000000-20000999, 1000 missions x 5 radios, fast, private, actions sampled)

Code: git commit ece72523458928bdd8887273b92b8fd3021892c9

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| g1t_priv | 4 | 8.375 ± 0.048 | 0.995 ± 0.001 | 0.000 ± 0.000 | 0.148 ± 0.008 | 9.572 ± 0.120 |
| g3a_priv | 4 | 8.416 ± 0.075 | 0.994 ± 0.000 | 0.000 ± 0.000 | 0.149 ± 0.008 | 9.538 ± 0.166 |
| g3_priv | 4 | 8.572 ± 0.050 | 0.993 ± 0.001 | 0.000 ± 0.000 | 0.246 ± 0.012 | 9.332 ± 0.163 |
| b1_sweep | - | 27.593 | 0.811 | 0.000 | 0.000 | 35.738 |
| b2_greedy | - | 19.241 | 0.833 | 0.000 | 0.031 | 18.629 |
| b2_radio_greedy | - | 13.712 | 0.922 | 0.000 | 0.207 | 12.504 |
| b3_transit | - | 11.744 | 0.970 | 0.000 | 0.050 | 19.467 |
| b3_lookahead | - | 11.974 | 0.967 | 0.000 | 0.055 | 18.025 |
| b3_miss_likelihood | - | 12.125 | 0.963 | 0.000 | 0.057 | 17.642 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_priv | 7.727 | 7.917 | 7.810 | 8.056 | 10.366 |
| g3a_priv | 7.757 | 7.806 | 7.920 | 8.092 | 10.506 |
| g3_priv | 8.034 | 8.006 | 8.107 | 8.359 | 10.354 |
| b1_sweep | 27.593 | 27.593 | 27.593 | 27.593 | 27.593 |
| b2_greedy | 19.241 | 19.241 | 19.241 | 19.241 | 19.241 |
| b2_radio_greedy | 12.883 | 12.941 | 13.053 | 13.065 | 16.616 |
| b3_transit | 10.867 | 10.713 | 10.956 | 10.842 | 15.345 |
| b3_lookahead | 10.845 | 10.708 | 11.157 | 11.246 | 15.911 |
| b3_miss_likelihood | 11.332 | 11.341 | 11.310 | 11.249 | 15.390 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_priv | 0.997 | 0.994 | 0.997 | 0.995 | 0.992 |
| g3a_priv | 0.997 | 0.996 | 0.995 | 0.997 | 0.987 |
| g3_priv | 0.994 | 0.997 | 0.994 | 0.991 | 0.990 |
| b1_sweep | 0.811 | 0.811 | 0.811 | 0.811 | 0.811 |
| b2_greedy | 0.833 | 0.833 | 0.833 | 0.833 | 0.833 |
| b2_radio_greedy | 0.933 | 0.926 | 0.932 | 0.935 | 0.885 |
| b3_transit | 0.983 | 0.988 | 0.985 | 0.986 | 0.907 |
| b3_lookahead | 0.982 | 0.988 | 0.986 | 0.978 | 0.902 |
| b3_miss_likelihood | 0.977 | 0.974 | 0.977 | 0.980 | 0.909 |

## Differences vs g1t_priv (method - g1t_priv; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| g3a_priv | capped_s | lower | 0.041 | [-0.119, 0.197] | 1/4 | no |
| g3a_priv | detection | higher | -0.001 | [-0.003, 0.001] | 0/4 | no |
| g3_priv | capped_s | lower | 0.197 | [0.042, 0.356] | 0/4 | no |
| g3_priv | detection | higher | -0.002 | [-0.004, 0.000] | 0/4 | no |

## Scripted references vs g1t_priv (scripted - g1t_priv; mission-level bootstrap, g1t_priv averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 19.218 | [18.371, 20.082] | no |
| b1_sweep | detection | -0.184 | [-0.209, -0.161] | no |
| b2_greedy | capped_s | 10.866 | [9.882, 11.871] | no |
| b2_greedy | detection | -0.162 | [-0.186, -0.139] | no |
| b2_radio_greedy | capped_s | 5.336 | [4.716, 5.978] | no |
| b2_radio_greedy | detection | -0.073 | [-0.087, -0.060] | no |
| b3_transit | capped_s | 3.369 | [2.881, 3.867] | no |
| b3_transit | detection | -0.025 | [-0.031, -0.020] | no |
| b3_lookahead | capped_s | 3.598 | [3.110, 4.082] | no |
| b3_lookahead | detection | -0.028 | [-0.034, -0.022] | no |
| b3_miss_likelihood | capped_s | 3.749 | [3.257, 4.272] | no |
| b3_miss_likelihood | detection | -0.032 | [-0.038, -0.025] | no |

## PPO diagnostics (Gate 4)

| run | updates | mean KL | mean clip | clip in band | EV first10 | EV last10 | entropy first | entropy last | Gate 4 failures |
|---|---|---|---|---|---|---|---|---|---|
| g1t_priv/seed0 | 387 | 0.0047 | 0.056 | 0.60 | 0.67 | 0.89 | 2.195 | 0.564 | none |
| g1t_priv/seed1 | 379 | 0.0047 | 0.056 | 0.56 | 0.83 | 0.89 | 2.193 | 0.628 | none |
| g1t_priv/seed2 | 394 | 0.0049 | 0.059 | 0.60 | 0.73 | 0.88 | 2.194 | 0.588 | none |
| g1t_priv/seed3 | 390 | 0.0046 | 0.054 | 0.57 | 0.81 | 0.89 | 2.195 | 0.609 | none |
| g3a_priv/seed0 | 385 | 0.0054 | 0.066 | 0.65 | 0.75 | 0.89 | 2.888 | 0.815 | none |
| g3a_priv/seed1 | 380 | 0.0058 | 0.071 | 0.69 | 0.81 | 0.90 | 2.887 | 0.832 | none |
| g3a_priv/seed2 | 370 | 0.0056 | 0.068 | 0.68 | 0.64 | 0.89 | 2.888 | 0.862 | none |
| g3a_priv/seed3 | 376 | 0.0056 | 0.068 | 0.65 | 0.82 | 0.90 | 2.887 | 0.825 | none |
| g3_priv/seed0 | 377 | 0.0056 | 0.069 | 0.67 | 0.82 | 0.89 | 2.889 | 0.763 | none |
| g3_priv/seed1 | 378 | 0.0058 | 0.070 | 0.71 | 0.77 | 0.89 | 2.886 | 0.826 | none |
| g3_priv/seed2 | 382 | 0.0057 | 0.069 | 0.68 | 0.80 | 0.89 | 2.887 | 0.855 | none |
| g3_priv/seed3 | 373 | 0.0056 | 0.067 | 0.67 | 0.84 | 0.90 | 2.888 | 0.856 | none |
