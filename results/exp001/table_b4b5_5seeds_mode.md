# Comparison (validation 20000000-20000999, 1000 missions x 5 radios, fast, standard, actions mode)

Code: git commit b3bd823b34054321ca622371f9248bc6cd37bf5a

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| b4 | 5 | 25.599 ± 2.659 | 0.651 ± 0.062 | 0.003 ± 0.002 | 0.147 ± 0.048 | 14.868 ± 0.887 |
| b5 | 5 | 24.561 ± 1.352 | 0.669 ± 0.045 | 0.002 ± 0.002 | 0.177 ± 0.026 | 15.899 ± 1.560 |
| b1_sweep | - | 27.593 | 0.811 | 0.000 | 0.000 | 35.738 |
| b2_greedy | - | 21.720 | 0.780 | 0.000 | 0.053 | 20.876 |
| b2_radio_greedy | - | 21.814 | 0.772 | 0.000 | 0.237 | 18.655 |
| b3_transit | - | 14.074 | 0.953 | 0.000 | 0.012 | 24.897 |
| b3_lookahead | - | 14.011 | 0.949 | 0.000 | 0.016 | 21.966 |
| b3_miss_likelihood | - | 14.929 | 0.950 | 0.000 | 0.034 | 23.237 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| b4 | 25.423 | 25.362 | 25.212 | 25.447 | 26.550 |
| b5 | 24.251 | 24.201 | 24.438 | 24.413 | 25.502 |
| b1_sweep | 27.593 | 27.593 | 27.593 | 27.593 | 27.593 |
| b2_greedy | 21.720 | 21.720 | 21.720 | 21.720 | 21.720 |
| b2_radio_greedy | 21.554 | 21.792 | 21.651 | 21.718 | 22.355 |
| b3_transit | 14.018 | 13.989 | 14.076 | 14.005 | 14.280 |
| b3_lookahead | 13.779 | 13.853 | 13.665 | 13.968 | 14.788 |
| b3_miss_likelihood | 14.985 | 14.970 | 15.216 | 14.793 | 14.678 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| b4 | 0.655 | 0.657 | 0.664 | 0.654 | 0.623 |
| b5 | 0.672 | 0.680 | 0.673 | 0.674 | 0.644 |
| b1_sweep | 0.811 | 0.811 | 0.811 | 0.811 | 0.811 |
| b2_greedy | 0.780 | 0.780 | 0.780 | 0.780 | 0.780 |
| b2_radio_greedy | 0.781 | 0.773 | 0.784 | 0.769 | 0.752 |
| b3_transit | 0.955 | 0.954 | 0.950 | 0.953 | 0.953 |
| b3_lookahead | 0.952 | 0.949 | 0.957 | 0.949 | 0.937 |
| b3_miss_likelihood | 0.953 | 0.945 | 0.945 | 0.955 | 0.951 |

## Differences vs b4 (method - b4; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| b5 | capped_s | lower | -1.037 | [-3.312, 1.498] | 4/5 | no |
| b5 | detection | higher | 0.018 | [-0.045, 0.079] | 4/5 | no |

## Scripted references vs b4 (scripted - b4; mission-level bootstrap, b4 averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 1.995 | [0.981, 3.031] | no |
| b1_sweep | detection | 0.160 | [0.131, 0.188] | yes |
| b2_greedy | capped_s | -3.879 | [-4.870, -2.852] | yes |
| b2_greedy | detection | 0.129 | [0.106, 0.153] | yes |
| b2_radio_greedy | capped_s | -3.785 | [-4.705, -2.839] | yes |
| b2_radio_greedy | detection | 0.121 | [0.100, 0.142] | yes |
| b3_transit | capped_s | -11.525 | [-12.270, -10.772] | yes |
| b3_transit | detection | 0.302 | [0.285, 0.319] | yes |
| b3_lookahead | capped_s | -11.588 | [-12.294, -10.899] | yes |
| b3_lookahead | detection | 0.298 | [0.282, 0.315] | yes |
| b3_miss_likelihood | capped_s | -10.670 | [-11.452, -9.855] | yes |
| b3_miss_likelihood | detection | 0.299 | [0.282, 0.316] | yes |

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
