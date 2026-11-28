# Comparison (validation 20000000-20000999, 1000 missions x 5 radios, fast, standard, actions sampled)

Code: git commit b3bd823b34054321ca622371f9248bc6cd37bf5a

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| b4 | 5 | 22.918 ± 1.662 | 0.737 ± 0.036 | 0.004 ± 0.001 | 0.191 ± 0.027 | 18.095 ± 0.776 |
| b5 | 5 | 22.586 ± 0.369 | 0.734 ± 0.013 | 0.003 ± 0.002 | 0.209 ± 0.031 | 18.620 ± 0.809 |
| b1_sweep | - | 27.593 | 0.811 | 0.000 | 0.000 | 35.738 |
| b2_greedy | - | 21.720 | 0.780 | 0.000 | 0.053 | 20.876 |
| b2_radio_greedy | - | 21.814 | 0.772 | 0.000 | 0.237 | 18.655 |
| b3_transit | - | 14.074 | 0.953 | 0.000 | 0.012 | 24.897 |
| b3_lookahead | - | 14.011 | 0.949 | 0.000 | 0.016 | 21.966 |
| b3_miss_likelihood | - | 14.929 | 0.950 | 0.000 | 0.034 | 23.237 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| b4 | 22.806 | 22.838 | 22.898 | 22.746 | 23.299 |
| b5 | 22.398 | 22.561 | 22.319 | 22.491 | 23.162 |
| b1_sweep | 27.593 | 27.593 | 27.593 | 27.593 | 27.593 |
| b2_greedy | 21.720 | 21.720 | 21.720 | 21.720 | 21.720 |
| b2_radio_greedy | 21.554 | 21.792 | 21.651 | 21.718 | 22.355 |
| b3_transit | 14.018 | 13.989 | 14.076 | 14.005 | 14.280 |
| b3_lookahead | 13.779 | 13.853 | 13.665 | 13.968 | 14.788 |
| b3_miss_likelihood | 14.985 | 14.970 | 15.216 | 14.793 | 14.678 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| b4 | 0.741 | 0.738 | 0.737 | 0.740 | 0.727 |
| b5 | 0.739 | 0.738 | 0.740 | 0.739 | 0.715 |
| b1_sweep | 0.811 | 0.811 | 0.811 | 0.811 | 0.811 |
| b2_greedy | 0.780 | 0.780 | 0.780 | 0.780 | 0.780 |
| b2_radio_greedy | 0.781 | 0.773 | 0.784 | 0.769 | 0.752 |
| b3_transit | 0.955 | 0.954 | 0.950 | 0.953 | 0.953 |
| b3_lookahead | 0.952 | 0.949 | 0.957 | 0.949 | 0.937 |
| b3_miss_likelihood | 0.953 | 0.945 | 0.945 | 0.955 | 0.951 |

## Differences vs b4 (method - b4; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| b5 | capped_s | lower | -0.332 | [-1.731, 1.186] | 4/5 | no |
| b5 | detection | higher | -0.002 | [-0.035, 0.030] | 2/5 | no |

## Scripted references vs b4 (scripted - b4; mission-level bootstrap, b4 averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 4.676 | [3.673, 5.724] | no |
| b1_sweep | detection | 0.074 | [0.046, 0.101] | yes |
| b2_greedy | capped_s | -1.198 | [-2.124, -0.238] | yes |
| b2_greedy | detection | 0.043 | [0.020, 0.066] | yes |
| b2_radio_greedy | capped_s | -1.104 | [-1.967, -0.214] | yes |
| b2_radio_greedy | detection | 0.035 | [0.015, 0.055] | yes |
| b3_transit | capped_s | -8.844 | [-9.559, -8.102] | yes |
| b3_transit | detection | 0.216 | [0.200, 0.233] | yes |
| b3_lookahead | capped_s | -8.907 | [-9.558, -8.268] | yes |
| b3_lookahead | detection | 0.212 | [0.197, 0.228] | yes |
| b3_miss_likelihood | capped_s | -7.989 | [-8.743, -7.225] | yes |
| b3_miss_likelihood | detection | 0.213 | [0.197, 0.229] | yes |

## PPO diagnostics (Gate 4)

| run | updates | mean KL | mean clip | clip in band | EV first10 | EV last10 | entropy first | entropy last | Gate 4 failures |
|---|---|---|---|---|---|---|---|---|---|
| b4/seed0 | 150 | 0.0052 | 0.065 | 0.71 | 0.25 | 0.51 | 2.195 | 0.575 | none |
| b4/seed1 | 148 | 0.0060 | 0.076 | 0.78 | 0.28 | 0.45 | 2.194 | 0.667 | none |
| b4/seed2 | 157 | 0.0060 | 0.075 | 0.73 | 0.10 | 0.50 | 2.194 | 0.592 | none |
| b4/seed3 | 148 | 0.0059 | 0.075 | 0.74 | 0.13 | 0.44 | 2.194 | 0.604 | none |
| b4/seed4 | 143 | 0.0058 | 0.074 | 0.76 | 0.25 | 0.41 | 2.193 | 0.492 | none |
| b5/seed0 | 152 | 0.0061 | 0.078 | 0.77 | 0.26 | 0.47 | 2.193 | 0.433 | none |
| b5/seed1 | 144 | 0.0052 | 0.064 | 0.69 | 0.12 | 0.47 | 2.194 | 0.589 | none |
| b5/seed2 | 148 | 0.0060 | 0.075 | 0.74 | 0.16 | 0.44 | 2.196 | 0.561 | none |
| b5/seed3 | 153 | 0.0056 | 0.069 | 0.73 | 0.26 | 0.51 | 2.194 | 0.533 | none |
| b5/seed4 | 148 | 0.0065 | 0.083 | 0.78 | 0.28 | 0.46 | 2.195 | 0.524 | none |
