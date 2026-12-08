# Comparison (test_fast 30000000-30000599, 600 missions x 5 radios, fast, standard, actions mode, 5 drones, 54 m map)

Code: git commit 57799cb8b3c10d7e490578f420e058c531f24643, f2566c30fa5ac54eed5ded8336e809b207ce1a4b

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| g1t_sf | 4 | 13.540 ± 0.561 | 0.982 ± 0.003 | 0.001 ± 0.001 | 0.102 ± 0.008 | 30.349 ± 1.273 |
| g1t_sf_ft | 4 | 13.105 ± 0.224 | 0.984 ± 0.001 | 0.000 ± 0.000 | 0.110 ± 0.007 | 29.722 ± 0.712 |
| b1_sweep | - | 30.733 | 0.907 | 0.000 | 0.108 | 71.937 |
| b2_greedy | - | 23.861 | 0.830 | 0.000 | 0.053 | 30.867 |
| b2_radio_greedy | - | 23.942 | 0.810 | 0.000 | 0.418 | 22.053 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_sf | 13.175 | 13.200 | 13.333 | 13.263 | 14.728 |
| g1t_sf_ft | 12.624 | 12.941 | 12.887 | 13.056 | 14.018 |
| b1_sweep | 30.733 | 30.733 | 30.733 | 30.733 | 30.733 |
| b2_greedy | 23.861 | 23.861 | 23.861 | 23.861 | 23.861 |
| b2_radio_greedy | 23.598 | 23.378 | 23.513 | 23.675 | 25.547 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_sf | 0.991 | 0.990 | 0.986 | 0.987 | 0.958 |
| g1t_sf_ft | 0.991 | 0.989 | 0.988 | 0.986 | 0.964 |
| b1_sweep | 0.907 | 0.907 | 0.907 | 0.907 | 0.907 |
| b2_greedy | 0.830 | 0.830 | 0.830 | 0.830 | 0.830 |
| b2_radio_greedy | 0.810 | 0.815 | 0.818 | 0.815 | 0.790 |

## Differences vs g1t_sf (method - g1t_sf; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| g1t_sf_ft | capped_s | lower | -0.435 | [-1.154, 0.176] | 4/4 | no |
| g1t_sf_ft | detection | higher | 0.001 | [-0.003, 0.006] | 3/4 | no |

## Scripted references vs g1t_sf (scripted - g1t_sf; mission-level bootstrap, g1t_sf averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 17.193 | [15.944, 18.401] | no |
| b1_sweep | detection | -0.076 | [-0.100, -0.052] | no |
| b2_greedy | capped_s | 10.321 | [8.732, 11.924] | no |
| b2_greedy | detection | -0.152 | [-0.181, -0.124] | no |
| b2_radio_greedy | capped_s | 10.402 | [8.919, 11.951] | no |
| b2_radio_greedy | detection | -0.173 | [-0.201, -0.146] | no |

## PPO diagnostics (Gate 4)

| run | updates | mean KL | mean clip | clip in band | EV first10 | EV last10 | entropy first | entropy last | Gate 4 failures |
|---|---|---|---|---|---|---|---|---|---|
| g1t_sf/seed0 | 245 | 0.0028 | 0.030 | 0.12 | 0.43 | 0.98 | 2.190 | 0.395 | mean clip fraction 0.030 outside (0.05, 0.3) |
| g1t_sf/seed1 | 260 | 0.0028 | 0.031 | 0.13 | 0.63 | 0.98 | 2.194 | 0.351 | mean clip fraction 0.031 outside (0.05, 0.3) |
| g1t_sf/seed2 | 260 | 0.0027 | 0.030 | 0.10 | 0.77 | 0.98 | 2.193 | 0.372 | mean clip fraction 0.030 outside (0.05, 0.3) |
| g1t_sf/seed3 | 249 | 0.0027 | 0.029 | 0.09 | 0.48 | 0.97 | 2.190 | 0.380 | mean clip fraction 0.029 outside (0.05, 0.3) |
| g1t_sf_ft/seed0 | 45 | 0.0049 | 0.026 | 0.02 | 0.91 | 0.97 | 0.403 | 0.382 | mean clip fraction 0.026 outside (0.05, 0.3) |
| g1t_sf_ft/seed1 | 46 | 0.0032 | 0.024 | 0.04 | 0.95 | 0.96 | 0.360 | 0.342 | mean clip fraction 0.024 outside (0.05, 0.3) |
| g1t_sf_ft/seed2 | 45 | 0.0029 | 0.024 | 0.04 | 0.95 | 0.97 | 0.386 | 0.357 | mean clip fraction 0.024 outside (0.05, 0.3) |
| g1t_sf_ft/seed3 | 44 | 0.0034 | 0.026 | 0.07 | 0.90 | 0.96 | 0.408 | 0.391 | mean clip fraction 0.026 outside (0.05, 0.3) |
