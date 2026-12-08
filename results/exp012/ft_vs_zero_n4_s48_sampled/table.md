# Comparison (validation 20000000-20000999, 1000 missions x 5 radios, fast, standard, actions sampled, 4 drones, 48 m map)

Code: git commit 57799cb8b3c10d7e490578f420e058c531f24643

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| g1t_sf | 4 | 12.829 ± 0.245 | 0.973 ± 0.002 | 0.000 ± 0.000 | 0.077 ± 0.007 | 25.703 ± 0.548 |
| g1t_sf_ft | 4 | 12.601 ± 0.085 | 0.975 ± 0.001 | 0.000 ± 0.000 | 0.071 ± 0.006 | 25.409 ± 0.378 |
| b1_sweep | - | 29.050 | 0.844 | 0.000 | 0.019 | 53.297 |
| b2_greedy | - | 22.734 | 0.804 | 0.000 | 0.062 | 26.264 |
| b2_radio_greedy | - | 21.919 | 0.800 | 0.000 | 0.360 | 20.117 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_sf | 12.639 | 12.436 | 12.510 | 12.690 | 13.869 |
| g1t_sf_ft | 12.246 | 12.248 | 12.287 | 12.444 | 13.779 |
| b1_sweep | 29.049 | 29.049 | 29.049 | 29.049 | 29.049 |
| b2_greedy | 22.734 | 22.734 | 22.734 | 22.734 | 22.734 |
| b2_radio_greedy | 21.535 | 21.608 | 21.227 | 21.610 | 23.615 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_sf | 0.976 | 0.982 | 0.980 | 0.977 | 0.951 |
| g1t_sf_ft | 0.982 | 0.982 | 0.983 | 0.981 | 0.948 |
| b1_sweep | 0.844 | 0.844 | 0.844 | 0.844 | 0.844 |
| b2_greedy | 0.804 | 0.804 | 0.804 | 0.804 | 0.804 |
| b2_radio_greedy | 0.808 | 0.804 | 0.817 | 0.805 | 0.768 |

## Differences vs g1t_sf (method - g1t_sf; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| g1t_sf_ft | capped_s | lower | -0.228 | [-0.620, 0.128] | 4/4 | no |
| g1t_sf_ft | detection | higher | 0.002 | [-0.002, 0.006] | 4/4 | no |

## Scripted references vs g1t_sf (scripted - g1t_sf; mission-level bootstrap, g1t_sf averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 16.221 | [15.225, 17.255] | no |
| b1_sweep | detection | -0.129 | [-0.152, -0.106] | no |
| b2_greedy | capped_s | 9.905 | [8.751, 11.065] | no |
| b2_greedy | detection | -0.169 | [-0.193, -0.146] | no |
| b2_radio_greedy | capped_s | 9.090 | [8.051, 10.118] | no |
| b2_radio_greedy | detection | -0.173 | [-0.194, -0.152] | no |

## PPO diagnostics (Gate 4)

| run | updates | mean KL | mean clip | clip in band | EV first10 | EV last10 | entropy first | entropy last | Gate 4 failures |
|---|---|---|---|---|---|---|---|---|---|
| g1t_sf/seed0 | 245 | 0.0028 | 0.030 | 0.12 | 0.43 | 0.98 | 2.190 | 0.395 | mean clip fraction 0.030 outside (0.05, 0.3) |
| g1t_sf/seed1 | 260 | 0.0028 | 0.031 | 0.13 | 0.63 | 0.98 | 2.194 | 0.351 | mean clip fraction 0.031 outside (0.05, 0.3) |
| g1t_sf/seed2 | 260 | 0.0027 | 0.030 | 0.10 | 0.77 | 0.98 | 2.193 | 0.372 | mean clip fraction 0.030 outside (0.05, 0.3) |
| g1t_sf/seed3 | 249 | 0.0027 | 0.029 | 0.09 | 0.48 | 0.97 | 2.190 | 0.380 | mean clip fraction 0.029 outside (0.05, 0.3) |
| g1t_sf_ft/seed0 | 46 | 0.0042 | 0.026 | 0.07 | 0.96 | 0.97 | 0.392 | 0.382 | mean clip fraction 0.026 outside (0.05, 0.3) |
| g1t_sf_ft/seed1 | 46 | 0.0028 | 0.025 | 0.11 | 0.96 | 0.98 | 0.350 | 0.343 | mean clip fraction 0.025 outside (0.05, 0.3) |
| g1t_sf_ft/seed2 | 46 | 0.0031 | 0.023 | 0.04 | 0.96 | 0.98 | 0.373 | 0.369 | mean clip fraction 0.023 outside (0.05, 0.3) |
| g1t_sf_ft/seed3 | 45 | 0.0027 | 0.024 | 0.04 | 0.96 | 0.98 | 0.384 | 0.370 | mean clip fraction 0.024 outside (0.05, 0.3) |
