# Comparison (test_fast 30000000-30000599, 600 missions x 5 radios, fast, standard, actions mode, 6 drones, 60 m map)

Code: git commit 57799cb8b3c10d7e490578f420e058c531f24643, f2566c30fa5ac54eed5ded8336e809b207ce1a4b

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| g1t_sf | 4 | 14.665 ± 0.632 | 0.980 ± 0.007 | 0.011 ± 0.004 | 0.106 ± 0.005 | 33.439 ± 0.735 |
| g1t_sf_ft | 4 | 13.272 ± 0.142 | 0.990 ± 0.002 | 0.001 ± 0.001 | 0.133 ± 0.014 | 31.513 ± 0.659 |
| b1_sweep | - | 33.248 | 0.920 | 0.000 | 0.056 | 91.618 |
| b2_greedy | - | 24.468 | 0.852 | 0.000 | 0.074 | 35.037 |
| b2_radio_greedy | - | 24.873 | 0.825 | 0.000 | 0.507 | 23.002 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_sf | 13.831 | 13.991 | 13.995 | 14.089 | 17.417 |
| g1t_sf_ft | 12.829 | 12.861 | 13.028 | 12.976 | 14.665 |
| b1_sweep | 33.248 | 33.248 | 33.248 | 33.248 | 33.248 |
| b2_greedy | 24.468 | 24.468 | 24.468 | 24.468 | 24.468 |
| b2_radio_greedy | 24.289 | 23.985 | 24.363 | 24.234 | 27.495 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_sf | 0.993 | 0.993 | 0.995 | 0.990 | 0.929 |
| g1t_sf_ft | 0.995 | 0.994 | 0.997 | 0.994 | 0.969 |
| b1_sweep | 0.920 | 0.920 | 0.920 | 0.920 | 0.920 |
| b2_greedy | 0.852 | 0.852 | 0.852 | 0.852 | 0.852 |
| b2_radio_greedy | 0.837 | 0.840 | 0.833 | 0.833 | 0.783 |

## Differences vs g1t_sf (method - g1t_sf; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| g1t_sf_ft | capped_s | lower | -1.393 | [-2.116, -0.627] | 4/4 | yes |
| g1t_sf_ft | detection | higher | 0.010 | [0.002, 0.017] | 4/4 | yes |

## Scripted references vs g1t_sf (scripted - g1t_sf; mission-level bootstrap, g1t_sf averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 18.583 | [17.323, 19.829] | no |
| b1_sweep | detection | -0.060 | [-0.083, -0.038] | no |
| b2_greedy | capped_s | 9.803 | [8.061, 11.557] | no |
| b2_greedy | detection | -0.128 | [-0.157, -0.101] | no |
| b2_radio_greedy | capped_s | 10.209 | [8.627, 11.920] | no |
| b2_radio_greedy | detection | -0.155 | [-0.183, -0.128] | no |

## PPO diagnostics (Gate 4)

| run | updates | mean KL | mean clip | clip in band | EV first10 | EV last10 | entropy first | entropy last | Gate 4 failures |
|---|---|---|---|---|---|---|---|---|---|
| g1t_sf/seed0 | 245 | 0.0028 | 0.030 | 0.12 | 0.43 | 0.98 | 2.190 | 0.395 | mean clip fraction 0.030 outside (0.05, 0.3) |
| g1t_sf/seed1 | 260 | 0.0028 | 0.031 | 0.13 | 0.63 | 0.98 | 2.194 | 0.351 | mean clip fraction 0.031 outside (0.05, 0.3) |
| g1t_sf/seed2 | 260 | 0.0027 | 0.030 | 0.10 | 0.77 | 0.98 | 2.193 | 0.372 | mean clip fraction 0.030 outside (0.05, 0.3) |
| g1t_sf/seed3 | 249 | 0.0027 | 0.029 | 0.09 | 0.48 | 0.97 | 2.190 | 0.380 | mean clip fraction 0.029 outside (0.05, 0.3) |
| g1t_sf_ft/seed0 | 42 | 0.0043 | 0.027 | 0.05 | 0.86 | 0.97 | 0.435 | 0.393 | mean clip fraction 0.027 outside (0.05, 0.3) |
| g1t_sf_ft/seed1 | 43 | 0.0038 | 0.026 | 0.05 | 0.91 | 0.97 | 0.386 | 0.356 | mean clip fraction 0.026 outside (0.05, 0.3) |
| g1t_sf_ft/seed2 | 43 | 0.0038 | 0.025 | 0.07 | 0.89 | 0.96 | 0.419 | 0.391 | mean clip fraction 0.025 outside (0.05, 0.3) |
| g1t_sf_ft/seed3 | 42 | 0.0038 | 0.028 | 0.10 | 0.78 | 0.96 | 0.462 | 0.388 | mean clip fraction 0.028 outside (0.05, 0.3) |
