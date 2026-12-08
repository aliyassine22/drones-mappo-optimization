# Comparison (validation 20000000-20000999, 1000 missions x 5 radios, fast, standard, actions sampled)

Code: git commit 61791fc867073f5e526095a7c2f81a69cb1eff49

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| g1t | 4 | 12.600 ± 0.132 | 0.953 ± 0.001 | 0.000 ± 0.000 | 0.025 ± 0.002 | 21.116 ± 0.266 |
| g1t_noid | 4 | 12.687 ± 0.128 | 0.954 ± 0.004 | 0.000 ± 0.000 | 0.028 ± 0.003 | 21.377 ± 0.223 |
| b1_sweep | - | 27.593 | 0.811 | 0.000 | 0.000 | 35.738 |
| b2_greedy | - | 21.720 | 0.780 | 0.000 | 0.053 | 20.876 |
| b2_radio_greedy | - | 21.814 | 0.772 | 0.000 | 0.237 | 18.655 |
| b3_transit | - | 14.074 | 0.953 | 0.000 | 0.012 | 24.897 |
| b3_lookahead | - | 14.011 | 0.949 | 0.000 | 0.016 | 21.966 |
| b3_miss_likelihood | - | 14.929 | 0.950 | 0.000 | 0.034 | 23.237 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t | 12.457 | 12.481 | 12.496 | 12.640 | 12.925 |
| g1t_noid | 12.566 | 12.607 | 12.479 | 12.788 | 12.993 |
| b1_sweep | 27.593 | 27.593 | 27.593 | 27.593 | 27.593 |
| b2_greedy | 21.720 | 21.720 | 21.720 | 21.720 | 21.720 |
| b2_radio_greedy | 21.554 | 21.792 | 21.651 | 21.718 | 22.355 |
| b3_transit | 14.018 | 13.989 | 14.076 | 14.005 | 14.280 |
| b3_lookahead | 13.779 | 13.853 | 13.665 | 13.968 | 14.788 |
| b3_miss_likelihood | 14.985 | 14.970 | 15.216 | 14.793 | 14.678 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t | 0.955 | 0.957 | 0.958 | 0.955 | 0.938 |
| g1t_noid | 0.957 | 0.957 | 0.958 | 0.954 | 0.942 |
| b1_sweep | 0.811 | 0.811 | 0.811 | 0.811 | 0.811 |
| b2_greedy | 0.780 | 0.780 | 0.780 | 0.780 | 0.780 |
| b2_radio_greedy | 0.781 | 0.773 | 0.784 | 0.769 | 0.752 |
| b3_transit | 0.955 | 0.954 | 0.950 | 0.953 | 0.953 |
| b3_lookahead | 0.952 | 0.949 | 0.957 | 0.949 | 0.937 |
| b3_miss_likelihood | 0.953 | 0.945 | 0.945 | 0.955 | 0.951 |

## Differences vs g1t (method - g1t; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| g1t_noid | capped_s | lower | 0.087 | [-0.269, 0.441] | 1/4 | no |
| g1t_noid | detection | higher | 0.001 | [-0.006, 0.007] | 3/4 | no |

## Scripted references vs g1t (scripted - g1t; mission-level bootstrap, g1t averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 14.994 | [14.029, 15.951] | no |
| b1_sweep | detection | -0.142 | [-0.167, -0.117] | no |
| b2_greedy | capped_s | 9.120 | [8.144, 10.139] | no |
| b2_greedy | detection | -0.173 | [-0.197, -0.149] | no |
| b2_radio_greedy | capped_s | 9.214 | [8.305, 10.143] | no |
| b2_radio_greedy | detection | -0.181 | [-0.202, -0.159] | no |
| b3_transit | capped_s | 1.474 | [0.905, 2.051] | no |
| b3_transit | detection | 0.000 | [-0.009, 0.010] | no |
| b3_lookahead | capped_s | 1.411 | [0.881, 1.940] | no |
| b3_lookahead | detection | -0.004 | [-0.013, 0.005] | no |
| b3_miss_likelihood | capped_s | 2.329 | [1.713, 2.952] | no |
| b3_miss_likelihood | detection | -0.003 | [-0.012, 0.006] | no |

## PPO diagnostics (Gate 4)

| run | updates | mean KL | mean clip | clip in band | EV first10 | EV last10 | entropy first | entropy last | Gate 4 failures |
|---|---|---|---|---|---|---|---|---|---|
| g1t/seed0 | 246 | 0.0043 | 0.051 | 0.61 | 0.48 | 0.98 | 2.196 | 0.513 | none |
| g1t/seed1 | 249 | 0.0044 | 0.052 | 0.59 | 0.85 | 0.97 | 2.192 | 0.507 | none |
| g1t/seed2 | 255 | 0.0042 | 0.049 | 0.53 | 0.76 | 0.97 | 2.194 | 0.504 | mean clip fraction 0.049 outside (0.05, 0.3) |
| g1t/seed3 | 253 | 0.0042 | 0.048 | 0.53 | 0.79 | 0.98 | 2.194 | 0.524 | mean clip fraction 0.048 outside (0.05, 0.3) |
| g1t_noid/seed0 | 250 | 0.0042 | 0.049 | 0.54 | 0.83 | 0.97 | 2.195 | 0.525 | mean clip fraction 0.049 outside (0.05, 0.3) |
| g1t_noid/seed1 | 250 | 0.0047 | 0.055 | 0.66 | 0.81 | 0.99 | 2.193 | 0.528 | none |
| g1t_noid/seed2 | 250 | 0.0044 | 0.052 | 0.51 | 0.77 | 0.99 | 2.195 | 0.513 | none |
| g1t_noid/seed3 | 249 | 0.0044 | 0.051 | 0.57 | 0.81 | 0.98 | 2.194 | 0.498 | none |
