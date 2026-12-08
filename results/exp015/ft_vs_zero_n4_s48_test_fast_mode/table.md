# Comparison (test_fast 30000000-30000599, 600 missions x 5 radios, fast, standard, actions mode, 4 drones, 48 m map)

Code: git commit 57799cb8b3c10d7e490578f420e058c531f24643, f2566c30fa5ac54eed5ded8336e809b207ce1a4b

## Methods (mean ± SD over seeds; scripted: one deterministic run)

| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |
|---|---|---|---|---|---|---|
| g1t_sf | 4 | 12.865 ± 0.156 | 0.973 ± 0.002 | 0.000 ± 0.000 | 0.080 ± 0.005 | 25.947 ± 0.256 |
| g1t_sf_ft | 4 | 12.786 ± 0.112 | 0.972 ± 0.003 | 0.000 ± 0.000 | 0.072 ± 0.005 | 25.982 ± 0.441 |
| b1_sweep | - | 28.568 | 0.872 | 0.000 | 0.019 | 52.813 |
| b2_greedy | - | 23.408 | 0.793 | 0.000 | 0.061 | 26.583 |
| b2_radio_greedy | - | 23.260 | 0.784 | 0.000 | 0.356 | 21.228 |

## Per radio: capped time (s) (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_sf | 12.437 | 12.554 | 12.533 | 12.854 | 13.949 |
| g1t_sf_ft | 12.301 | 12.330 | 12.459 | 12.788 | 14.053 |
| b1_sweep | 28.567 | 28.567 | 28.567 | 28.567 | 28.567 |
| b2_greedy | 23.408 | 23.408 | 23.408 | 23.408 | 23.408 |
| b2_radio_greedy | 22.765 | 23.239 | 22.827 | 23.080 | 24.388 |

## Per radio: detection (exploratory)

| method | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| g1t_sf | 0.980 | 0.978 | 0.981 | 0.976 | 0.948 |
| g1t_sf_ft | 0.980 | 0.979 | 0.980 | 0.975 | 0.944 |
| b1_sweep | 0.872 | 0.872 | 0.872 | 0.872 | 0.872 |
| b2_greedy | 0.793 | 0.793 | 0.793 | 0.793 | 0.793 |
| b2_radio_greedy | 0.788 | 0.793 | 0.797 | 0.783 | 0.757 |

## Differences vs g1t_sf (method - g1t_sf; two-level bootstrap, 10000 resamples)

| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |
|---|---|---|---|---|---|---|
| g1t_sf_ft | capped_s | lower | -0.079 | [-0.479, 0.326] | 3/4 | no |
| g1t_sf_ft | detection | higher | -0.001 | [-0.007, 0.004] | 1/4 | no |

## Scripted references vs g1t_sf (scripted - g1t_sf; mission-level bootstrap, g1t_sf averaged over seeds)

| policy | metric | difference | 95% interval | scripted better |
|---|---|---|---|---|
| b1_sweep | capped_s | 15.702 | [14.489, 16.890] | no |
| b1_sweep | detection | -0.101 | [-0.129, -0.074] | no |
| b2_greedy | capped_s | 10.543 | [9.068, 12.081] | no |
| b2_greedy | detection | -0.179 | [-0.211, -0.149] | no |
| b2_radio_greedy | capped_s | 10.395 | [9.066, 11.783] | no |
| b2_radio_greedy | detection | -0.189 | [-0.218, -0.161] | no |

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
