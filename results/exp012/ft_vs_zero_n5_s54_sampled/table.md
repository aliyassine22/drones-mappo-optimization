# Comparison (validation 20000000-20000999, 1000 missions x 5 radios, fast, standard, actions sampled, 5 drones, 54 m map)

Code: git commit 57799cb8b3c10d7e490578f420e058c531f24643

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| g1t_sf | 4 | 13.333 ± 0.353 | 0.982 ± 0.002 | 0.002 ± 0.001 | 0.097 ± 0.007 | 29.862 ± 0.600 |
| g1t_sf_ft | 4 | 12.468 ± 0.193 | 0.986 ± 0.002 | 0.000 ± 0.000 | 0.103 ± 0.001 | 28.044 ± 0.450 |
| b1_sweep | - | 30.696 | 0.897 | 0.000 | 0.108 | 71.553 |
| b2_greedy | - | 22.790 | 0.840 | 0.000 | 0.053 | 29.664 |
| b2_radio_greedy | - | 22.687 | 0.831 | 0.000 | 0.414 | 21.315 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_sf | 12.932 | 12.959 | 13.013 | 13.117 | 14.644 |
| g1t_sf_ft | 12.173 | 12.058 | 12.201 | 12.434 | 13.472 |
| b1_sweep | 30.696 | 30.696 | 30.696 | 30.696 | 30.696 |
| b2_greedy | 22.790 | 22.790 | 22.790 | 22.790 | 22.790 |
| b2_radio_greedy | 22.206 | 22.067 | 22.181 | 22.538 | 24.442 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_sf | 0.990 | 0.988 | 0.989 | 0.987 | 0.958 |
| g1t_sf_ft | 0.989 | 0.993 | 0.990 | 0.991 | 0.969 |
| b1_sweep | 0.897 | 0.897 | 0.897 | 0.897 | 0.897 |
| b2_greedy | 0.840 | 0.840 | 0.840 | 0.840 | 0.840 |
| b2_radio_greedy | 0.837 | 0.842 | 0.842 | 0.838 | 0.797 |

## Differences vs g1t_sf (method - g1t_sf; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| g1t_sf_ft | capped_s | lower | -0.865 | [-1.390, -0.402] | 4/4 | yes |
| g1t_sf_ft | detection | higher | 0.004 | [0.000, 0.008] | 4/4 | yes |

## Scripted references vs g1t_sf (scripted - g1t_sf; mission-level bootstrap, g1t_sf averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 17.363 | [16.366, 18.349] | no |
| b1_sweep | detection | -0.085 | [-0.105, -0.067] | no |
| b2_greedy | capped_s | 9.457 | [8.214, 10.685] | no |
| b2_greedy | detection | -0.142 | [-0.165, -0.121] | no |
| b2_radio_greedy | capped_s | 9.354 | [8.218, 10.473] | no |
| b2_radio_greedy | detection | -0.151 | [-0.171, -0.132] | no |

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
