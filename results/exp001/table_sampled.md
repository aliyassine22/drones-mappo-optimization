# Comparison (validation 20000000-20000999, 1000 missions x 5 radios, fast, standard, actions sampled)

Code: git commit b3bd823b34054321ca622371f9248bc6cd37bf5a

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| b4 | 4 | 22.374 ± 1.311 | 0.749 ± 0.025 | 0.004 ± 0.001 | 0.193 ± 0.031 | 18.338 ± 0.640 |
| b5 | 4 | 22.552 ± 0.417 | 0.734 ± 0.015 | 0.003 ± 0.002 | 0.212 ± 0.034 | 18.548 ± 0.915 |
| b6 | 4 | 23.100 ± 0.779 | 0.735 ± 0.013 | 0.004 ± 0.003 | 0.181 ± 0.038 | 19.567 ± 0.508 |
| b7 | 4 | 22.198 ± 0.840 | 0.748 ± 0.023 | 0.002 ± 0.001 | 0.184 ± 0.029 | 18.621 ± 0.768 |
| b1_sweep | - | 27.593 | 0.811 | 0.000 | 0.000 | 35.738 |
| b2_greedy | - | 21.720 | 0.780 | 0.000 | 0.053 | 20.876 |
| b2_radio_greedy | - | 21.814 | 0.772 | 0.000 | 0.237 | 18.655 |
| b3_transit | - | 14.074 | 0.953 | 0.000 | 0.012 | 24.897 |
| b3_lookahead | - | 14.011 | 0.949 | 0.000 | 0.016 | 21.966 |
| b3_miss_likelihood | - | 14.929 | 0.950 | 0.000 | 0.034 | 23.237 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| b4 | 22.286 | 22.319 | 22.269 | 22.184 | 22.814 |
| b5 | 22.227 | 22.532 | 22.306 | 22.377 | 23.316 |
| b6 | 22.786 | 22.965 | 22.634 | 22.831 | 24.283 |
| b7 | 22.288 | 21.977 | 22.125 | 22.146 | 22.454 |
| b1_sweep | 27.593 | 27.593 | 27.593 | 27.593 | 27.593 |
| b2_greedy | 21.720 | 21.720 | 21.720 | 21.720 | 21.720 |
| b2_radio_greedy | 21.554 | 21.792 | 21.651 | 21.718 | 22.355 |
| b3_transit | 14.018 | 13.989 | 14.076 | 14.005 | 14.280 |
| b3_lookahead | 13.779 | 13.853 | 13.665 | 13.968 | 14.788 |
| b3_miss_likelihood | 14.985 | 14.970 | 15.216 | 14.793 | 14.678 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| b4 | 0.752 | 0.750 | 0.753 | 0.753 | 0.738 |
| b5 | 0.744 | 0.737 | 0.739 | 0.740 | 0.711 |
| b6 | 0.743 | 0.735 | 0.747 | 0.738 | 0.714 |
| b7 | 0.743 | 0.752 | 0.745 | 0.752 | 0.749 |
| b1_sweep | 0.811 | 0.811 | 0.811 | 0.811 | 0.811 |
| b2_greedy | 0.780 | 0.780 | 0.780 | 0.780 | 0.780 |
| b2_radio_greedy | 0.781 | 0.773 | 0.784 | 0.769 | 0.752 |
| b3_transit | 0.955 | 0.954 | 0.950 | 0.953 | 0.953 |
| b3_lookahead | 0.952 | 0.949 | 0.957 | 0.949 | 0.937 |
| b3_miss_likelihood | 0.953 | 0.945 | 0.945 | 0.955 | 0.951 |

## Differences vs b4 (method - b4; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| b5 | capped_s | lower | 0.177 | [-1.073, 1.597] | 2/4 | no |
| b5 | detection | higher | -0.015 | [-0.045, 0.012] | 0/4 | no |
| b6 | capped_s | lower | 0.725 | [-0.652, 2.254] | 1/4 | no |
| b6 | detection | higher | -0.014 | [-0.043, 0.013] | 0/4 | no |
| b7 | capped_s | lower | -0.176 | [-1.568, 1.381] | 3/4 | no |
| b7 | detection | higher | -0.001 | [-0.034, 0.030] | 2/4 | no |

## Scripted references vs b4 (scripted - b4; mission-level bootstrap, b4 averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 5.219 | [4.196, 6.277] | no |
| b1_sweep | detection | 0.062 | [0.034, 0.089] | yes |
| b2_greedy | capped_s | -0.654 | [-1.594, 0.305] | no |
| b2_greedy | detection | 0.031 | [0.007, 0.053] | yes |
| b2_radio_greedy | capped_s | -0.561 | [-1.415, 0.325] | no |
| b2_radio_greedy | detection | 0.023 | [0.002, 0.043] | yes |
| b3_transit | capped_s | -8.301 | [-9.025, -7.543] | yes |
| b3_transit | detection | 0.204 | [0.187, 0.220] | yes |
| b3_lookahead | capped_s | -8.364 | [-9.026, -7.718] | yes |
| b3_lookahead | detection | 0.200 | [0.184, 0.215] | yes |
| b3_miss_likelihood | capped_s | -7.446 | [-8.202, -6.684] | yes |
| b3_miss_likelihood | detection | 0.201 | [0.184, 0.217] | yes |

## PPO diagnostics (Gate 4)

| run | updates | mean KL | mean clip | clip in band | EV first10 | EV last10 | entropy first | entropy last | Gate 4 failures |
|---|---|---|---|---|---|---|---|---|---|
| b4/seed0 | 150 | 0.0052 | 0.065 | 0.71 | 0.25 | 0.51 | 2.195 | 0.575 | none |
| b4/seed1 | 148 | 0.0060 | 0.076 | 0.78 | 0.28 | 0.45 | 2.194 | 0.667 | none |
| b4/seed2 | 157 | 0.0060 | 0.075 | 0.73 | 0.10 | 0.50 | 2.194 | 0.592 | none |
| b4/seed3 | 148 | 0.0059 | 0.075 | 0.74 | 0.13 | 0.44 | 2.194 | 0.604 | none |
| b5/seed0 | 152 | 0.0061 | 0.078 | 0.77 | 0.26 | 0.47 | 2.193 | 0.433 | none |
| b5/seed1 | 144 | 0.0052 | 0.064 | 0.69 | 0.12 | 0.47 | 2.194 | 0.589 | none |
| b5/seed2 | 148 | 0.0060 | 0.075 | 0.74 | 0.16 | 0.44 | 2.196 | 0.561 | none |
| b5/seed3 | 153 | 0.0056 | 0.069 | 0.73 | 0.26 | 0.51 | 2.194 | 0.533 | none |
| b6/seed0 | 149 | 0.0058 | 0.073 | 0.70 | 0.23 | 0.59 | 2.195 | 0.514 | none |
| b6/seed1 | 150 | 0.0059 | 0.074 | 0.76 | 0.41 | 0.58 | 2.192 | 0.646 | none |
| b6/seed2 | 151 | 0.0059 | 0.075 | 0.73 | 0.29 | 0.60 | 2.194 | 0.533 | none |
| b6/seed3 | 144 | 0.0053 | 0.066 | 0.75 | 0.35 | 0.57 | 2.195 | 0.648 | none |
| b7/seed0 | 146 | 0.0064 | 0.083 | 0.79 | -0.72 | 0.47 | 2.192 | 0.610 | none |
| b7/seed1 | 150 | 0.0062 | 0.079 | 0.79 | -0.16 | 0.47 | 2.194 | 0.634 | none |
| b7/seed2 | 154 | 0.0063 | 0.080 | 0.77 | -0.30 | 0.49 | 2.192 | 0.512 | none |
| b7/seed3 | 154 | 0.0062 | 0.079 | 0.75 | -0.35 | 0.47 | 2.193 | 0.633 | none |
