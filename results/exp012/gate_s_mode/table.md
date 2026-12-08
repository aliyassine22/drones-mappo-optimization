# Comparison (validation 20000000-20000999, 1000 missions x 5 radios, fast, standard, actions mode)

Code: git commit 57799cb8b3c10d7e490578f420e058c531f24643, 61791fc867073f5e526095a7c2f81a69cb1eff49

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| g1t_noid | 4 | 12.627 ± 0.250 | 0.953 ± 0.004 | 0.000 ± 0.000 | 0.029 ± 0.003 | 21.368 ± 0.387 |
| g1t_sf | 4 | 12.989 ± 0.112 | 0.956 ± 0.002 | 0.000 ± 0.000 | 0.050 ± 0.008 | 21.528 ± 0.274 |
| b1_sweep | - | 27.593 | 0.811 | 0.000 | 0.000 | 35.738 |
| b2_greedy | - | 21.720 | 0.780 | 0.000 | 0.053 | 20.876 |
| b2_radio_greedy | - | 21.814 | 0.772 | 0.000 | 0.237 | 18.655 |
| b3_transit | - | 14.074 | 0.953 | 0.000 | 0.012 | 24.897 |
| b3_lookahead | - | 14.011 | 0.949 | 0.000 | 0.016 | 21.966 |
| b3_miss_likelihood | - | 14.929 | 0.950 | 0.000 | 0.034 | 23.237 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_noid | 12.493 | 12.589 | 12.553 | 12.624 | 12.878 |
| g1t_sf | 12.813 | 12.564 | 12.681 | 12.945 | 13.943 |
| b1_sweep | 27.593 | 27.593 | 27.593 | 27.593 | 27.593 |
| b2_greedy | 21.720 | 21.720 | 21.720 | 21.720 | 21.720 |
| b2_radio_greedy | 21.554 | 21.792 | 21.651 | 21.718 | 22.355 |
| b3_transit | 14.018 | 13.989 | 14.076 | 14.005 | 14.280 |
| b3_lookahead | 13.779 | 13.853 | 13.665 | 13.968 | 14.788 |
| b3_miss_likelihood | 14.985 | 14.970 | 15.216 | 14.793 | 14.678 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_noid | 0.961 | 0.954 | 0.956 | 0.953 | 0.943 |
| g1t_sf | 0.962 | 0.966 | 0.966 | 0.958 | 0.927 |
| b1_sweep | 0.811 | 0.811 | 0.811 | 0.811 | 0.811 |
| b2_greedy | 0.780 | 0.780 | 0.780 | 0.780 | 0.780 |
| b2_radio_greedy | 0.781 | 0.773 | 0.784 | 0.769 | 0.752 |
| b3_transit | 0.955 | 0.954 | 0.950 | 0.953 | 0.953 |
| b3_lookahead | 0.952 | 0.949 | 0.957 | 0.949 | 0.937 |
| b3_miss_likelihood | 0.953 | 0.945 | 0.945 | 0.955 | 0.951 |

## Differences vs g1t_noid (method - g1t_noid; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| g1t_sf | capped_s | lower | 0.362 | [-0.086, 0.799] | 0/4 | no |
| g1t_sf | detection | higher | 0.002 | [-0.005, 0.009] | 4/4 | no |

## Scripted references vs g1t_noid (scripted - g1t_noid; mission-level bootstrap, g1t_noid averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 14.966 | [14.003, 15.926] | no |
| b1_sweep | detection | -0.142 | [-0.168, -0.118] | no |
| b2_greedy | capped_s | 9.093 | [8.116, 10.099] | no |
| b2_greedy | detection | -0.173 | [-0.198, -0.150] | no |
| b2_radio_greedy | capped_s | 9.186 | [8.266, 10.129] | no |
| b2_radio_greedy | detection | -0.182 | [-0.203, -0.160] | no |
| b3_transit | capped_s | 1.446 | [0.859, 2.048] | no |
| b3_transit | detection | -0.000 | [-0.010, 0.009] | no |
| b3_lookahead | capped_s | 1.383 | [0.835, 1.934] | no |
| b3_lookahead | detection | -0.005 | [-0.014, 0.004] | no |
| b3_miss_likelihood | capped_s | 2.301 | [1.672, 2.934] | no |
| b3_miss_likelihood | detection | -0.004 | [-0.013, 0.005] | no |

## PPO diagnostics (Gate 4)

| run | updates | mean KL | mean clip | clip in band | EV first10 | EV last10 | entropy first | entropy last | Gate 4 failures |
|---|---|---|---|---|---|---|---|---|---|
| g1t_noid/seed0 | 250 | 0.0042 | 0.049 | 0.54 | 0.83 | 0.97 | 2.195 | 0.525 | mean clip fraction 0.049 outside (0.05, 0.3) |
| g1t_noid/seed1 | 250 | 0.0047 | 0.055 | 0.66 | 0.81 | 0.99 | 2.193 | 0.528 | none |
| g1t_noid/seed2 | 250 | 0.0044 | 0.052 | 0.51 | 0.77 | 0.99 | 2.195 | 0.513 | none |
| g1t_noid/seed3 | 249 | 0.0044 | 0.051 | 0.57 | 0.81 | 0.98 | 2.194 | 0.498 | none |
| g1t_sf/seed0 | 245 | 0.0028 | 0.030 | 0.12 | 0.43 | 0.98 | 2.190 | 0.395 | mean clip fraction 0.030 outside (0.05, 0.3) |
| g1t_sf/seed1 | 260 | 0.0028 | 0.031 | 0.13 | 0.63 | 0.98 | 2.194 | 0.351 | mean clip fraction 0.031 outside (0.05, 0.3) |
| g1t_sf/seed2 | 260 | 0.0027 | 0.030 | 0.10 | 0.77 | 0.98 | 2.193 | 0.372 | mean clip fraction 0.030 outside (0.05, 0.3) |
| g1t_sf/seed3 | 249 | 0.0027 | 0.029 | 0.09 | 0.48 | 0.97 | 2.190 | 0.380 | mean clip fraction 0.029 outside (0.05, 0.3) |
