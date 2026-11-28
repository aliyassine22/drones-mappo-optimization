# Comparison (validation 20000000-20000999, 1000 missions x 5 radios, fast, standard, actions mode)

Code: git commit 515a5b06ab52eed91adf3a842e845ab3da8a724d, b3bd823b34054321ca622371f9248bc6cd37bf5a

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| b4 | 4 | 24.739 ± 2.121 | 0.672 ± 0.046 | 0.003 ± 0.002 | 0.150 ± 0.055 | 15.134 ± 0.760 |
| g1 | 4 | 13.130 ± 0.124 | 0.956 ± 0.004 | 0.000 ± 0.000 | 0.034 ± 0.006 | 22.474 ± 0.310 |
| b1_sweep | - | 27.593 | 0.811 | 0.000 | 0.000 | 35.738 |
| b2_greedy | - | 21.720 | 0.780 | 0.000 | 0.053 | 20.876 |
| b2_radio_greedy | - | 21.814 | 0.772 | 0.000 | 0.237 | 18.655 |
| b3_transit | - | 14.074 | 0.953 | 0.000 | 0.012 | 24.897 |
| b3_lookahead | - | 14.011 | 0.949 | 0.000 | 0.016 | 21.966 |
| b3_miss_likelihood | - | 14.929 | 0.950 | 0.000 | 0.034 | 23.237 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| b4 | 24.477 | 24.501 | 24.218 | 24.547 | 25.950 |
| g1 | 13.034 | 12.943 | 12.869 | 13.170 | 13.634 |
| b1_sweep | 27.593 | 27.593 | 27.593 | 27.593 | 27.593 |
| b2_greedy | 21.720 | 21.720 | 21.720 | 21.720 | 21.720 |
| b2_radio_greedy | 21.554 | 21.792 | 21.651 | 21.718 | 22.355 |
| b3_transit | 14.018 | 13.989 | 14.076 | 14.005 | 14.280 |
| b3_lookahead | 13.779 | 13.853 | 13.665 | 13.968 | 14.788 |
| b3_miss_likelihood | 14.985 | 14.970 | 15.216 | 14.793 | 14.678 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| b4 | 0.678 | 0.679 | 0.688 | 0.675 | 0.639 |
| g1 | 0.962 | 0.958 | 0.966 | 0.951 | 0.945 |
| b1_sweep | 0.811 | 0.811 | 0.811 | 0.811 | 0.811 |
| b2_greedy | 0.780 | 0.780 | 0.780 | 0.780 | 0.780 |
| b2_radio_greedy | 0.781 | 0.773 | 0.784 | 0.769 | 0.752 |
| b3_transit | 0.955 | 0.954 | 0.950 | 0.953 | 0.953 |
| b3_lookahead | 0.952 | 0.949 | 0.957 | 0.949 | 0.937 |
| b3_miss_likelihood | 0.953 | 0.945 | 0.945 | 0.955 | 0.951 |

## Differences vs b4 (method - b4; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| g1 | capped_s | lower | -11.609 | [-13.312, -9.468] | 4/4 | yes |
| g1 | detection | higher | 0.284 | [0.240, 0.324] | 4/4 | yes |

## Scripted references vs b4 (scripted - b4; mission-level bootstrap, b4 averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 2.855 | [1.822, 3.919] | no |
| b1_sweep | detection | 0.139 | [0.110, 0.167] | yes |
| b2_greedy | capped_s | -3.019 | [-4.007, -1.989] | yes |
| b2_greedy | detection | 0.108 | [0.084, 0.132] | yes |
| b2_radio_greedy | capped_s | -2.925 | [-3.839, -1.973] | yes |
| b2_radio_greedy | detection | 0.100 | [0.078, 0.121] | yes |
| b3_transit | capped_s | -10.665 | [-11.417, -9.914] | yes |
| b3_transit | detection | 0.281 | [0.264, 0.298] | yes |
| b3_lookahead | capped_s | -10.728 | [-11.437, -10.043] | yes |
| b3_lookahead | detection | 0.277 | [0.260, 0.294] | yes |
| b3_miss_likelihood | capped_s | -9.810 | [-10.598, -9.010] | yes |
| b3_miss_likelihood | detection | 0.278 | [0.261, 0.295] | yes |

## PPO diagnostics (Gate 4)

| run | updates | mean KL | mean clip | clip in band | EV first10 | EV last10 | entropy first | entropy last | Gate 4 failures |
|---|---|---|---|---|---|---|---|---|---|
| b4/seed0 | 150 | 0.0052 | 0.065 | 0.71 | 0.25 | 0.51 | 2.195 | 0.575 | none |
| b4/seed1 | 148 | 0.0060 | 0.076 | 0.78 | 0.28 | 0.45 | 2.194 | 0.667 | none |
| b4/seed2 | 157 | 0.0060 | 0.075 | 0.73 | 0.10 | 0.50 | 2.194 | 0.592 | none |
| b4/seed3 | 148 | 0.0059 | 0.075 | 0.74 | 0.13 | 0.44 | 2.194 | 0.604 | none |
| g1/seed0 | 249 | 0.0041 | 0.051 | 0.55 | 0.65 | 0.99 | 2.195 | 0.395 | none |
| g1/seed1 | 247 | 0.0046 | 0.057 | 0.63 | 0.69 | 0.99 | 2.191 | 0.402 | none |
| g1/seed2 | 249 | 0.0046 | 0.057 | 0.62 | 0.28 | 0.99 | 2.193 | 0.413 | none |
| g1/seed3 | 250 | 0.0043 | 0.053 | 0.58 | 0.53 | 0.99 | 2.194 | 0.415 | none |
