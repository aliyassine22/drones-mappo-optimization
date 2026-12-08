**EXPLORATORY: the validation split was already seen (EXP-014, post hoc); the confirmatory split is test_fast.**

# EXP-015 B: F vs re-tuned CEM by radio condition (sampled actions for F, seeds 0-3; validation 1000 missions x 5 radios)

| rung | F off | CEM off | HR1 F - CEM, off [95%] | Bonferroni [99.17%] | F seeds above CEM | CEM faster / F faster | HR2 D [95%] | Bonferroni [99.17%] | F seeds D > 0 | depends on communication / reverse |
|---|---|---|---|---|---|---|---|---|---|---|
| 4@48 m | 13.78 | 13.65 | +0.12 [-0.61, +0.85] | [-0.87, +1.10] | 2/4 | no / no | +1.21 [+0.55, +1.86] | [+0.34, +2.12] | 4/4 | yes / no |
| 5@54 m | 13.47 | 12.74 | +0.73 [+0.10, +1.35] | [-0.14, +1.57] | 4/4 | yes / no | +1.46 [+0.92, +1.99] | [+0.75, +2.17] | 4/4 | yes / no |
| 6@60 m | 14.40 | 13.38 | +1.02 [+0.40, +1.64] | [+0.17, +1.85] | 4/4 | yes / no | +1.41 [+0.90, +1.91] | [+0.76, +2.09] | 4/4 | yes / no |

Descriptive: F - CEM per radio condition [95%, missions]

| rung | reliable | scattered | burst5 | burst25 | off |
|---|---|---|---|---|---|
| 4@48 m | -1.05 [-1.75, -0.36] | -0.92 [-1.62, -0.23] | -1.19 [-1.89, -0.50] | -1.18 [-1.92, -0.45] | +0.12 [-0.61, +0.85] |
| 5@54 m | -0.83 [-1.47, -0.21] | -0.81 [-1.42, -0.23] | -0.70 [-1.32, -0.10] | -0.57 [-1.21, +0.05] | +0.73 [+0.10, +1.35] |
| 6@60 m | -0.53 [-1.11, +0.03] | -0.47 [-1.08, +0.14] | -0.41 [-1.01, +0.17] | -0.12 [-0.70, +0.45] | +1.02 [+0.40, +1.64] |
