# Comparison (validation 20000000-20000999, 1000 missions x 5 radios, fast, standard, actions sampled, 6 drones, 60 m map)

Code: git commit 57799cb8b3c10d7e490578f420e058c531f24643

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| g1t_sf | 4 | 14.405 ± 0.674 | 0.984 ± 0.008 | 0.006 ± 0.007 | 0.105 ± 0.009 | 34.043 ± 0.787 |
| g1t_sf_ft | 4 | 13.213 ± 0.226 | 0.990 ± 0.001 | 0.000 ± 0.000 | 0.133 ± 0.011 | 31.171 ± 0.737 |
| b1_sweep | - | 33.509 | 0.902 | 0.000 | 0.056 | 91.695 |
| b2_greedy | - | 23.865 | 0.855 | 0.000 | 0.072 | 33.934 |
| b2_radio_greedy | - | 24.396 | 0.831 | 0.000 | 0.507 | 22.244 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_sf | 13.714 | 13.697 | 14.012 | 13.934 | 16.666 |
| g1t_sf_ft | 12.791 | 12.859 | 12.912 | 13.098 | 14.403 |
| b1_sweep | 33.509 | 33.509 | 33.509 | 33.509 | 33.509 |
| b2_greedy | 23.865 | 23.865 | 23.865 | 23.865 | 23.865 |
| b2_radio_greedy | 23.776 | 23.843 | 23.607 | 23.895 | 26.860 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_sf | 0.993 | 0.995 | 0.992 | 0.992 | 0.949 |
| g1t_sf_ft | 0.994 | 0.996 | 0.997 | 0.995 | 0.970 |
| b1_sweep | 0.902 | 0.902 | 0.902 | 0.902 | 0.902 |
| b2_greedy | 0.855 | 0.855 | 0.855 | 0.855 | 0.855 |
| b2_radio_greedy | 0.836 | 0.844 | 0.845 | 0.832 | 0.797 |

## Differences vs g1t_sf (method - g1t_sf; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| g1t_sf_ft | capped_s | lower | -1.192 | [-1.941, -0.496] | 4/4 | yes |
| g1t_sf_ft | detection | higher | 0.006 | [-0.000, 0.015] | 4/4 | no |

## Scripted references vs g1t_sf (scripted - g1t_sf; mission-level bootstrap, g1t_sf averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 19.104 | [18.096, 20.119] | no |
| b1_sweep | detection | -0.082 | [-0.100, -0.064] | no |
| b2_greedy | capped_s | 9.460 | [8.148, 10.834] | no |
| b2_greedy | detection | -0.129 | [-0.151, -0.108] | no |
| b2_radio_greedy | capped_s | 9.992 | [8.741, 11.254] | no |
| b2_radio_greedy | detection | -0.153 | [-0.174, -0.133] | no |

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
