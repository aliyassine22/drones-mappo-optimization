# Comparison (validation 20000000-20000999, 1000 missions x 5 radios, fast, hard, actions sampled)

Code: git commit 158a0e3152b414a08d4c37067ffd494e3e223548

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| b4_hard | 4 | 36.374 ± 0.263 | 0.422 ± 0.008 | 0.003 ± 0.001 | 0.229 ± 0.019 | 24.810 ± 0.884 |
| b5_hard | 4 | 36.699 ± 0.390 | 0.419 ± 0.012 | 0.003 ± 0.001 | 0.192 ± 0.047 | 26.068 ± 1.074 |
| b6_hard | 4 | 36.778 ± 1.044 | 0.421 ± 0.026 | 0.005 ± 0.003 | 0.199 ± 0.026 | 26.425 ± 1.494 |
| b7_hard | 4 | 36.849 ± 0.781 | 0.415 ± 0.030 | 0.004 ± 0.003 | 0.228 ± 0.046 | 26.630 ± 1.249 |
| g1_hard | 4 | 26.325 ± 0.278 | 0.730 ± 0.005 | 0.000 ± 0.000 | 0.112 ± 0.013 | 39.821 ± 1.275 |
| b1_sweep | - | 36.274 | 0.516 | 0.000 | 0.000 | 46.412 |
| b2_greedy | - | 33.587 | 0.509 | 0.000 | 0.055 | 29.350 |
| b2_radio_greedy | - | 33.755 | 0.500 | 0.000 | 0.246 | 26.660 |
| b3_transit | - | 26.438 | 0.753 | 0.000 | 0.009 | 45.114 |
| b3_lookahead | - | 26.842 | 0.732 | 0.000 | 0.013 | 38.608 |
| b3_miss_likelihood | - | 26.429 | 0.746 | 0.000 | 0.025 | 39.469 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| b4_hard | 36.308 | 36.150 | 36.506 | 36.602 | 36.302 |
| b5_hard | 36.700 | 36.802 | 36.677 | 36.591 | 36.724 |
| b6_hard | 36.944 | 36.936 | 36.843 | 36.758 | 36.410 |
| b7_hard | 36.898 | 36.823 | 36.829 | 36.903 | 36.790 |
| g1_hard | 26.094 | 26.176 | 26.325 | 26.457 | 26.574 |
| b1_sweep | 36.274 | 36.274 | 36.274 | 36.274 | 36.274 |
| b2_greedy | 33.587 | 33.587 | 33.587 | 33.587 | 33.587 |
| b2_radio_greedy | 33.355 | 33.736 | 33.771 | 33.407 | 34.509 |
| b3_transit | 26.453 | 26.301 | 26.497 | 26.616 | 26.325 |
| b3_lookahead | 26.805 | 26.735 | 26.924 | 26.791 | 26.953 |
| b3_miss_likelihood | 26.481 | 26.443 | 26.245 | 26.551 | 26.422 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| b4_hard | 0.424 | 0.432 | 0.420 | 0.414 | 0.420 |
| b5_hard | 0.418 | 0.414 | 0.421 | 0.420 | 0.423 |
| b6_hard | 0.415 | 0.415 | 0.418 | 0.423 | 0.434 |
| b7_hard | 0.416 | 0.421 | 0.410 | 0.408 | 0.421 |
| g1_hard | 0.738 | 0.738 | 0.733 | 0.728 | 0.711 |
| b1_sweep | 0.516 | 0.516 | 0.516 | 0.516 | 0.516 |
| b2_greedy | 0.509 | 0.509 | 0.509 | 0.509 | 0.509 |
| b2_radio_greedy | 0.514 | 0.499 | 0.500 | 0.508 | 0.479 |
| b3_transit | 0.756 | 0.765 | 0.754 | 0.737 | 0.753 |
| b3_lookahead | 0.723 | 0.731 | 0.738 | 0.730 | 0.738 |
| b3_miss_likelihood | 0.747 | 0.748 | 0.750 | 0.751 | 0.733 |

## Differences vs b4_hard (method - b4_hard; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| b5_hard | capped_s | lower | 0.325 | [-0.451, 1.126] | 0/4 | no |
| b5_hard | detection | higher | -0.003 | [-0.025, 0.019] | 3/4 | no |
| b6_hard | capped_s | lower | 0.404 | [-0.800, 1.540] | 2/4 | no |
| b6_hard | detection | higher | -0.001 | [-0.030, 0.030] | 2/4 | no |
| b7_hard | capped_s | lower | 0.475 | [-0.550, 1.435] | 1/4 | no |
| b7_hard | detection | higher | -0.007 | [-0.037, 0.028] | 1/4 | no |
| g1_hard | capped_s | lower | -10.048 | [-10.981, -9.113] | 4/4 | yes |
| g1_hard | detection | higher | 0.307 | [0.285, 0.330] | 4/4 | yes |

## Scripted references vs b4_hard (scripted - b4_hard; mission-level bootstrap, b4_hard averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | -0.100 | [-1.193, 1.024] | no |
| b1_sweep | detection | 0.094 | [0.059, 0.128] | yes |
| b2_greedy | capped_s | -2.787 | [-3.879, -1.714] | yes |
| b2_greedy | detection | 0.087 | [0.059, 0.115] | yes |
| b2_radio_greedy | capped_s | -2.618 | [-3.622, -1.623] | yes |
| b2_radio_greedy | detection | 0.078 | [0.054, 0.103] | yes |
| b3_transit | capped_s | -9.935 | [-10.957, -8.890] | yes |
| b3_transit | detection | 0.331 | [0.306, 0.355] | yes |
| b3_lookahead | capped_s | -9.532 | [-10.521, -8.557] | yes |
| b3_lookahead | detection | 0.310 | [0.287, 0.333] | yes |
| b3_miss_likelihood | capped_s | -9.945 | [-10.885, -8.988] | yes |
| b3_miss_likelihood | detection | 0.324 | [0.302, 0.345] | yes |

**b4_hard does not beat B1 sweep on capped time: training is suspect (EXP-001).**

## PPO diagnostics (Gate 4)

| run | updates | mean KL | mean clip | clip in band | EV first10 | EV last10 | entropy first | entropy last | Gate 4 failures |
|---|---|---|---|---|---|---|---|---|---|
| b4_hard/seed0 | 101 | 0.0055 | 0.067 | 0.71 | 0.19 | 0.21 | 2.194 | 0.625 | none |
| b4_hard/seed1 | 101 | 0.0049 | 0.056 | 0.58 | 0.18 | 0.18 | 2.195 | 0.900 | explained variance not rising |
| b4_hard/seed2 | 103 | 0.0050 | 0.057 | 0.60 | 0.10 | 0.21 | 2.194 | 0.744 | none |
| b4_hard/seed3 | 102 | 0.0052 | 0.060 | 0.66 | 0.06 | 0.18 | 2.195 | 0.835 | none |
| b5_hard/seed0 | 104 | 0.0050 | 0.060 | 0.63 | 0.17 | 0.21 | 2.194 | 0.599 | none |
| b5_hard/seed1 | 101 | 0.0051 | 0.059 | 0.65 | 0.09 | 0.20 | 2.193 | 0.675 | none |
| b5_hard/seed2 | 99 | 0.0054 | 0.062 | 0.66 | 0.05 | 0.21 | 2.193 | 0.821 | none |
| b5_hard/seed3 | 102 | 0.0050 | 0.055 | 0.59 | 0.20 | 0.21 | 2.194 | 0.924 | none |
| b6_hard/seed0 | 102 | 0.0047 | 0.052 | 0.55 | 0.44 | 0.52 | 2.196 | 0.868 | none |
| b6_hard/seed1 | 101 | 0.0048 | 0.053 | 0.62 | 0.42 | 0.54 | 2.194 | 0.917 | none |
| b6_hard/seed2 | 102 | 0.0047 | 0.052 | 0.61 | 0.49 | 0.48 | 2.196 | 0.820 | explained variance not rising |
| b6_hard/seed3 | 101 | 0.0047 | 0.050 | 0.51 | 0.44 | 0.49 | 2.193 | 1.026 | none |
| b7_hard/seed0 | 102 | 0.0054 | 0.065 | 0.69 | -0.91 | 0.19 | 2.193 | 0.648 | none |
| b7_hard/seed1 | 102 | 0.0049 | 0.055 | 0.58 | -0.32 | 0.18 | 2.194 | 0.843 | none |
| b7_hard/seed2 | 102 | 0.0055 | 0.065 | 0.70 | -0.49 | 0.18 | 2.195 | 0.804 | none |
| b7_hard/seed3 | 103 | 0.0045 | 0.050 | 0.54 | -0.59 | 0.19 | 2.193 | 0.738 | mean clip fraction 0.050 outside (0.05, 0.3) |
| g1_hard/seed0 | 129 | 0.0042 | 0.047 | 0.43 | 0.60 | 0.99 | 2.196 | 0.588 | mean clip fraction 0.047 outside (0.05, 0.3) |
| g1_hard/seed1 | 131 | 0.0046 | 0.054 | 0.61 | 0.57 | 0.99 | 2.195 | 0.557 | none |
| g1_hard/seed2 | 132 | 0.0045 | 0.053 | 0.58 | 0.35 | 0.99 | 2.194 | 0.616 | none |
| g1_hard/seed3 | 130 | 0.0046 | 0.054 | 0.60 | 0.35 | 0.99 | 2.193 | 0.590 | none |
