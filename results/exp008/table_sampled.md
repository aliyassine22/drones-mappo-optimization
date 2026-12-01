# Comparison (validation 20000000-20000999, 1000 missions x 5 radios, fast, standard, actions sampled)

Code: git commit 515a5b06ab52eed91adf3a842e845ab3da8a724d, a44b78477733227dabf334a6a388b4ec011e91a8, b3bd823b34054321ca622371f9248bc6cd37bf5a

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| g1 | 4 | 13.046 ± 0.114 | 0.957 ± 0.003 | 0.000 ± 0.000 | 0.033 ± 0.006 | 22.273 ± 0.432 |
| g1t | 4 | 12.564 ± 0.230 | 0.954 ± 0.003 | 0.000 ± 0.000 | 0.028 ± 0.006 | 21.139 ± 0.471 |
| b1_sweep | - | 27.593 | 0.811 | 0.000 | 0.000 | 35.738 |
| b2_greedy | - | 21.720 | 0.780 | 0.000 | 0.053 | 20.876 |
| b2_radio_greedy | - | 21.814 | 0.772 | 0.000 | 0.237 | 18.655 |
| b3_transit | - | 14.074 | 0.953 | 0.000 | 0.012 | 24.897 |
| b3_lookahead | - | 14.011 | 0.949 | 0.000 | 0.016 | 21.966 |
| b3_miss_likelihood | - | 14.929 | 0.950 | 0.000 | 0.034 | 23.237 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1 | 12.870 | 12.858 | 12.921 | 13.050 | 13.534 |
| g1t | 12.386 | 12.425 | 12.447 | 12.559 | 13.005 |
| b1_sweep | 27.593 | 27.593 | 27.593 | 27.593 | 27.593 |
| b2_greedy | 21.720 | 21.720 | 21.720 | 21.720 | 21.720 |
| b2_radio_greedy | 21.554 | 21.792 | 21.651 | 21.718 | 22.355 |
| b3_transit | 14.018 | 13.989 | 14.076 | 14.005 | 14.280 |
| b3_lookahead | 13.779 | 13.853 | 13.665 | 13.968 | 14.788 |
| b3_miss_likelihood | 14.985 | 14.970 | 15.216 | 14.793 | 14.678 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1 | 0.960 | 0.963 | 0.960 | 0.953 | 0.950 |
| g1t | 0.959 | 0.957 | 0.959 | 0.954 | 0.940 |
| b1_sweep | 0.811 | 0.811 | 0.811 | 0.811 | 0.811 |
| b2_greedy | 0.780 | 0.780 | 0.780 | 0.780 | 0.780 |
| b2_radio_greedy | 0.781 | 0.773 | 0.784 | 0.769 | 0.752 |
| b3_transit | 0.955 | 0.954 | 0.950 | 0.953 | 0.953 |
| b3_lookahead | 0.952 | 0.949 | 0.957 | 0.949 | 0.937 |
| b3_miss_likelihood | 0.953 | 0.945 | 0.945 | 0.955 | 0.951 |

## Differences vs g1 (method - g1; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| g1t | capped_s | lower | -0.482 | [-0.890, -0.066] | 4/4 | yes |
| g1t | detection | higher | -0.003 | [-0.010, 0.004] | 1/4 | no |

## Scripted references vs g1 (scripted - g1; mission-level bootstrap, g1 averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 14.547 | [13.571, 15.504] | no |
| b1_sweep | detection | -0.146 | [-0.171, -0.122] | no |
| b2_greedy | capped_s | 8.674 | [7.677, 9.708] | no |
| b2_greedy | detection | -0.177 | [-0.202, -0.153] | no |
| b2_radio_greedy | capped_s | 8.767 | [7.833, 9.716] | no |
| b2_radio_greedy | detection | -0.185 | [-0.207, -0.164] | no |
| b3_transit | capped_s | 1.027 | [0.410, 1.652] | no |
| b3_transit | detection | -0.004 | [-0.014, 0.006] | no |
| b3_lookahead | capped_s | 0.964 | [0.407, 1.533] | no |
| b3_lookahead | detection | -0.008 | [-0.017, 0.000] | no |
| b3_miss_likelihood | capped_s | 1.882 | [1.236, 2.533] | no |
| b3_miss_likelihood | detection | -0.007 | [-0.016, 0.001] | no |

## PPO diagnostics (Gate 4)

| run | updates | mean KL | mean clip | clip in band | EV first10 | EV last10 | entropy first | entropy last | Gate 4 failures |
|---|---|---|---|---|---|---|---|---|---|
| g1/seed0 | 249 | 0.0041 | 0.051 | 0.55 | 0.65 | 0.99 | 2.195 | 0.395 | none |
| g1/seed1 | 247 | 0.0046 | 0.057 | 0.63 | 0.69 | 0.99 | 2.191 | 0.402 | none |
| g1/seed2 | 249 | 0.0046 | 0.057 | 0.62 | 0.28 | 0.99 | 2.193 | 0.413 | none |
| g1/seed3 | 250 | 0.0043 | 0.053 | 0.58 | 0.53 | 0.99 | 2.194 | 0.415 | none |
| g1t/seed0 | 245 | 0.0044 | 0.052 | 0.59 | 0.48 | 0.99 | 2.196 | 0.520 | none |
| g1t/seed1 | 249 | 0.0045 | 0.053 | 0.59 | 0.85 | 0.98 | 2.192 | 0.510 | none |
| g1t/seed2 | 257 | 0.0042 | 0.049 | 0.54 | 0.76 | 0.99 | 2.194 | 0.452 | mean clip fraction 0.049 outside (0.05, 0.3) |
| g1t/seed3 | 252 | 0.0043 | 0.051 | 0.57 | 0.76 | 0.98 | 2.194 | 0.498 | none |
