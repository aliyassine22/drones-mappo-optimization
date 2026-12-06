# Comparison (validation 20000000-20000999, 1000 missions x 5 radios, fast, standard, actions mode, 6 drones, 60 m map)

Code: git commit 57799cb8b3c10d7e490578f420e058c531f24643

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| g1t_sf | 4 | 14.822 ± 0.761 | 0.976 ± 0.009 | 0.014 ± 0.009 | 0.113 ± 0.006 | 33.077 ± 0.604 |
| g1t_sf_ft | 4 | 13.182 ± 0.159 | 0.990 ± 0.001 | 0.001 ± 0.001 | 0.134 ± 0.009 | 30.959 ± 0.658 |
| b1_sweep | - | 33.509 | 0.902 | 0.000 | 0.056 | 91.695 |
| b2_greedy | - | 23.865 | 0.855 | 0.000 | 0.072 | 33.934 |
| b2_radio_greedy | - | 24.396 | 0.831 | 0.000 | 0.507 | 22.244 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_sf | 13.957 | 14.167 | 14.135 | 14.248 | 17.601 |
| g1t_sf_ft | 12.803 | 12.838 | 12.825 | 12.868 | 14.574 |
| b1_sweep | 33.509 | 33.509 | 33.509 | 33.509 | 33.509 |
| b2_greedy | 23.865 | 23.865 | 23.865 | 23.865 | 23.865 |
| b2_radio_greedy | 23.776 | 23.843 | 23.607 | 23.895 | 26.860 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_sf | 0.992 | 0.989 | 0.990 | 0.986 | 0.921 |
| g1t_sf_ft | 0.997 | 0.995 | 0.997 | 0.995 | 0.966 |
| b1_sweep | 0.902 | 0.902 | 0.902 | 0.902 | 0.902 |
| b2_greedy | 0.855 | 0.855 | 0.855 | 0.855 | 0.855 |
| b2_radio_greedy | 0.836 | 0.844 | 0.845 | 0.832 | 0.797 |

## Differences vs g1t_sf (method - g1t_sf; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| g1t_sf_ft | capped_s | lower | -1.640 | [-2.417, -0.869] | 4/4 | yes |
| g1t_sf_ft | detection | higher | 0.014 | [0.006, 0.023] | 4/4 | yes |

## Scripted references vs g1t_sf (scripted - g1t_sf; mission-level bootstrap, g1t_sf averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 18.687 | [17.651, 19.713] | no |
| b1_sweep | detection | -0.074 | [-0.092, -0.055] | no |
| b2_greedy | capped_s | 9.043 | [7.743, 10.405] | no |
| b2_greedy | detection | -0.121 | [-0.143, -0.100] | no |
| b2_radio_greedy | capped_s | 9.575 | [8.331, 10.819] | no |
| b2_radio_greedy | detection | -0.145 | [-0.165, -0.125] | no |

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
