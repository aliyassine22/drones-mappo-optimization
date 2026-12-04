# Comparison (validation 20000000-20000999, 1000 missions x 5 radios, fast, hard, actions sampled)

Code: git commit 158a0e3152b414a08d4c37067ffd494e3e223548, f5d53ff5b59029195fe5dcaeb9444ef5a154652c

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| g1_hard | 4 | 26.325 ± 0.278 | 0.730 ± 0.005 | 0.000 ± 0.000 | 0.112 ± 0.013 | 39.821 ± 1.275 |
| g1t_hard | 4 | 26.708 ± 0.445 | 0.689 ± 0.011 | 0.000 ± 0.000 | 0.136 ± 0.015 | 37.971 ± 0.697 |
| b1_sweep | - | 36.274 | 0.516 | 0.000 | 0.000 | 46.412 |
| b2_greedy | - | 33.587 | 0.509 | 0.000 | 0.055 | 29.350 |
| b2_radio_greedy | - | 33.755 | 0.500 | 0.000 | 0.246 | 26.660 |
| b3_transit | - | 26.438 | 0.753 | 0.000 | 0.009 | 45.114 |
| b3_lookahead | - | 26.842 | 0.732 | 0.000 | 0.013 | 38.608 |
| b3_miss_likelihood | - | 26.429 | 0.746 | 0.000 | 0.025 | 39.469 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1_hard | 26.094 | 26.176 | 26.325 | 26.457 | 26.574 |
| g1t_hard | 26.566 | 26.628 | 26.670 | 26.787 | 26.890 |
| b1_sweep | 36.274 | 36.274 | 36.274 | 36.274 | 36.274 |
| b2_greedy | 33.587 | 33.587 | 33.587 | 33.587 | 33.587 |
| b2_radio_greedy | 33.355 | 33.736 | 33.771 | 33.407 | 34.509 |
| b3_transit | 26.453 | 26.301 | 26.497 | 26.616 | 26.325 |
| b3_lookahead | 26.805 | 26.735 | 26.924 | 26.791 | 26.953 |
| b3_miss_likelihood | 26.481 | 26.443 | 26.245 | 26.551 | 26.422 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1_hard | 0.738 | 0.738 | 0.733 | 0.728 | 0.711 |
| g1t_hard | 0.691 | 0.692 | 0.696 | 0.690 | 0.677 |
| b1_sweep | 0.516 | 0.516 | 0.516 | 0.516 | 0.516 |
| b2_greedy | 0.509 | 0.509 | 0.509 | 0.509 | 0.509 |
| b2_radio_greedy | 0.514 | 0.499 | 0.500 | 0.508 | 0.479 |
| b3_transit | 0.756 | 0.765 | 0.754 | 0.737 | 0.753 |
| b3_lookahead | 0.723 | 0.731 | 0.738 | 0.730 | 0.738 |
| b3_miss_likelihood | 0.747 | 0.748 | 0.750 | 0.751 | 0.733 |

## Differences vs g1_hard (method - g1_hard; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| g1t_hard | capped_s | lower | 0.383 | [-0.426, 1.209] | 1/4 | no |
| g1t_hard | detection | higher | -0.040 | [-0.060, -0.022] | 0/4 | no |

## Scripted references vs g1_hard (scripted - g1_hard; mission-level bootstrap, g1_hard averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 9.949 | [8.708, 11.200] | no |
| b1_sweep | detection | -0.213 | [-0.249, -0.179] | no |
| b2_greedy | capped_s | 7.261 | [6.069, 8.463] | no |
| b2_greedy | detection | -0.221 | [-0.250, -0.191] | no |
| b2_radio_greedy | capped_s | 7.430 | [6.344, 8.528] | no |
| b2_radio_greedy | detection | -0.230 | [-0.255, -0.203] | no |
| b3_transit | capped_s | 0.113 | [-0.873, 1.118] | no |
| b3_transit | detection | 0.024 | [0.002, 0.044] | yes |
| b3_lookahead | capped_s | 0.517 | [-0.401, 1.447] | no |
| b3_lookahead | detection | 0.003 | [-0.018, 0.023] | no |
| b3_miss_likelihood | capped_s | 0.103 | [-0.795, 1.003] | no |
| b3_miss_likelihood | detection | 0.016 | [-0.002, 0.035] | no |

## PPO diagnostics (Gate 4)

| run | updates | mean KL | mean clip | clip in band | EV first10 | EV last10 | entropy first | entropy last | Gate 4 failures |
|---|---|---|---|---|---|---|---|---|---|
| g1_hard/seed0 | 129 | 0.0042 | 0.047 | 0.43 | 0.60 | 0.99 | 2.196 | 0.588 | mean clip fraction 0.047 outside (0.05, 0.3) |
| g1_hard/seed1 | 131 | 0.0046 | 0.054 | 0.61 | 0.57 | 0.99 | 2.195 | 0.557 | none |
| g1_hard/seed2 | 132 | 0.0045 | 0.053 | 0.58 | 0.35 | 0.99 | 2.194 | 0.616 | none |
| g1_hard/seed3 | 130 | 0.0046 | 0.054 | 0.60 | 0.35 | 0.99 | 2.193 | 0.590 | none |
| g1t_hard/seed0 | 127 | 0.0038 | 0.039 | 0.22 | 0.50 | 0.99 | 2.196 | 0.797 | mean clip fraction 0.039 outside (0.05, 0.3) |
| g1t_hard/seed1 | 126 | 0.0043 | 0.047 | 0.47 | 0.87 | 1.00 | 2.193 | 0.785 | mean clip fraction 0.047 outside (0.05, 0.3) |
| g1t_hard/seed2 | 130 | 0.0043 | 0.047 | 0.45 | 0.87 | 0.99 | 2.196 | 0.784 | mean clip fraction 0.047 outside (0.05, 0.3) |
| g1t_hard/seed3 | 128 | 0.0043 | 0.047 | 0.47 | 0.78 | 1.00 | 2.194 | 0.749 | mean clip fraction 0.047 outside (0.05, 0.3) |
