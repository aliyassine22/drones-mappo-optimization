# Comparison (validation 20000000-20000999, 1000 missions x 5 radios, fast, standard, actions mode)

Code: git commit 515a5b06ab52eed91adf3a842e845ab3da8a724d, 5f32837a36e06350b50560457114b4fb5ddd2bcc, b3bd823b34054321ca622371f9248bc6cd37bf5a

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| g1 | 4 | 13.130 ± 0.124 | 0.956 ± 0.004 | 0.000 ± 0.000 | 0.034 ± 0.006 | 22.474 ± 0.310 |
| g2_wi05 | 4 | 13.095 ± 0.108 | 0.959 ± 0.004 | 0.000 ± 0.000 | 0.037 ± 0.004 | 22.013 ± 0.375 |
| g2_wi10 | 4 | 13.335 ± 0.090 | 0.955 ± 0.004 | 0.000 ± 0.000 | 0.048 ± 0.002 | 21.871 ± 0.133 |
| b1_sweep | - | 27.593 | 0.811 | 0.000 | 0.000 | 35.738 |
| b2_greedy | - | 21.720 | 0.780 | 0.000 | 0.053 | 20.876 |
| b2_radio_greedy | - | 21.814 | 0.772 | 0.000 | 0.237 | 18.655 |
| b3_transit | - | 14.074 | 0.953 | 0.000 | 0.012 | 24.897 |
| b3_lookahead | - | 14.011 | 0.949 | 0.000 | 0.016 | 21.966 |
| b3_miss_likelihood | - | 14.929 | 0.950 | 0.000 | 0.034 | 23.237 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1 | 13.034 | 12.943 | 12.869 | 13.170 | 13.634 |
| g2_wi05 | 12.855 | 12.872 | 13.072 | 13.138 | 13.540 |
| g2_wi10 | 13.243 | 13.205 | 13.296 | 13.389 | 13.543 |
| b1_sweep | 27.593 | 27.593 | 27.593 | 27.593 | 27.593 |
| b2_greedy | 21.720 | 21.720 | 21.720 | 21.720 | 21.720 |
| b2_radio_greedy | 21.554 | 21.792 | 21.651 | 21.718 | 22.355 |
| b3_transit | 14.018 | 13.989 | 14.076 | 14.005 | 14.280 |
| b3_lookahead | 13.779 | 13.853 | 13.665 | 13.968 | 14.788 |
| b3_miss_likelihood | 14.985 | 14.970 | 15.216 | 14.793 | 14.678 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1 | 0.962 | 0.958 | 0.966 | 0.951 | 0.945 |
| g2_wi05 | 0.964 | 0.963 | 0.960 | 0.957 | 0.950 |
| g2_wi10 | 0.958 | 0.961 | 0.955 | 0.956 | 0.944 |
| b1_sweep | 0.811 | 0.811 | 0.811 | 0.811 | 0.811 |
| b2_greedy | 0.780 | 0.780 | 0.780 | 0.780 | 0.780 |
| b2_radio_greedy | 0.781 | 0.773 | 0.784 | 0.769 | 0.752 |
| b3_transit | 0.955 | 0.954 | 0.950 | 0.953 | 0.953 |
| b3_lookahead | 0.952 | 0.949 | 0.957 | 0.949 | 0.937 |
| b3_miss_likelihood | 0.953 | 0.945 | 0.945 | 0.955 | 0.951 |

## Differences vs g1 (method - g1; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| g2_wi05 | capped_s | lower | -0.035 | [-0.560, 0.480] | 3/4 | no |
| g2_wi05 | detection | higher | 0.003 | [-0.005, 0.010] | 3/4 | no |
| g2_wi10 | capped_s | lower | 0.205 | [-0.358, 0.755] | 0/4 | no |
| g2_wi10 | detection | higher | -0.001 | [-0.009, 0.007] | 2/4 | no |

## Scripted references vs g1 (scripted - g1; mission-level bootstrap, g1 averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 14.464 | [13.497, 15.418] | no |
| b1_sweep | detection | -0.145 | [-0.171, -0.121] | no |
| b2_greedy | capped_s | 8.590 | [7.563, 9.646] | no |
| b2_greedy | detection | -0.176 | [-0.201, -0.152] | no |
| b2_radio_greedy | capped_s | 8.684 | [7.732, 9.656] | no |
| b2_radio_greedy | detection | -0.184 | [-0.206, -0.162] | no |
| b3_transit | capped_s | 0.944 | [0.328, 1.573] | no |
| b3_transit | detection | -0.003 | [-0.013, 0.006] | no |
| b3_lookahead | capped_s | 0.881 | [0.304, 1.460] | no |
| b3_lookahead | detection | -0.007 | [-0.017, 0.001] | no |
| b3_miss_likelihood | capped_s | 1.799 | [1.139, 2.467] | no |
| b3_miss_likelihood | detection | -0.006 | [-0.016, 0.002] | no |

## PPO diagnostics (Gate 4)

| run | updates | mean KL | mean clip | clip in band | EV first10 | EV last10 | entropy first | entropy last | Gate 4 failures |
|---|---|---|---|---|---|---|---|---|---|
| g1/seed0 | 249 | 0.0041 | 0.051 | 0.55 | 0.65 | 0.99 | 2.195 | 0.395 | none |
| g1/seed1 | 247 | 0.0046 | 0.057 | 0.63 | 0.69 | 0.99 | 2.191 | 0.402 | none |
| g1/seed2 | 249 | 0.0046 | 0.057 | 0.62 | 0.28 | 0.99 | 2.193 | 0.413 | none |
| g1/seed3 | 250 | 0.0043 | 0.053 | 0.58 | 0.53 | 0.99 | 2.194 | 0.415 | none |
| g2_wi05/seed0 | 255 | 0.0044 | 0.056 | 0.59 | 0.57 | 0.99 | 2.192 | 0.352 | none |
| g2_wi05/seed1 | 255 | 0.0047 | 0.059 | 0.63 | 0.63 | 0.99 | 2.194 | 0.357 | none |
| g2_wi05/seed2 | 259 | 0.0045 | 0.056 | 0.59 | 0.67 | 0.99 | 2.195 | 0.342 | none |
| g2_wi05/seed3 | 255 | 0.0043 | 0.053 | 0.57 | 0.51 | 0.99 | 2.191 | 0.356 | none |
| g2_wi10/seed0 | 254 | 0.0044 | 0.056 | 0.59 | 0.56 | 0.98 | 2.192 | 0.355 | none |
| g2_wi10/seed1 | 256 | 0.0045 | 0.057 | 0.59 | 0.62 | 0.98 | 2.193 | 0.362 | none |
| g2_wi10/seed2 | 255 | 0.0047 | 0.059 | 0.63 | 0.67 | 0.98 | 2.194 | 0.351 | none |
| g2_wi10/seed3 | 251 | 0.0042 | 0.051 | 0.49 | 0.55 | 0.98 | 2.192 | 0.392 | none |
