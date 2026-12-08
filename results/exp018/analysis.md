# EXP-013 analysis (private variant, validation 1000 missions x 5 radios, seeds 0-3, sampled)

| Policy | Time per seed (s) | Mean time (s) | Bytes / mission | Found |
|---|---|---|---|---|
| G1-T, always sends (EXP-012) | 8.33 · 8.43 · 8.34 · 8.40 | 8.38 | 1246 | 0.995 |
| G1-T + hand-written on_new rule | 8.48 · 8.54 · 8.47 · 8.48 | 8.49 | 428 | 0.995 |
| G3, learned send (EXP-012) | 8.60 · 8.51 · 8.56 · 8.62 | 8.57 | 807 | 0.993 |
| G3 actor + hand-written on_new rule | 8.74 · 8.58 · 8.67 · 8.72 | 8.68 | 448 | 0.993 |

## Comparisons (difference = first - second; two-level bootstrap 95% interval)

- G3 (learned send) - G1-T with on_new, time: +0.08 [-0.08, +0.24], 0/4 seeds lower
- G3 (learned send) - G1-T with on_new, bytes: +378 [+321, +438], 0/4 seeds lower
- G1-T with on_new - G1-T always, time: +0.12 [+0.00, +0.24], 0/4 seeds lower
- G1-T with on_new - G1-T always, bytes: -818 [-890, -750], 4/4 seeds lower
- G3 actor with on_new - G3 learned send, time: +0.11 [-0.04, +0.26], 0/4 seeds lower
- G3 actor with on_new - G3 learned send, bytes: -359 [-418, -303], 4/4 seeds lower

## Scripted references (time / bytes per mission)

| Policy | always (EXP-012) | on_new | never |
|---|---|---|---|
| b2_radio_greedy | 13.71 s / 2755 B | 13.83 s / 766 B | 16.62 s / 0 B |
|  ↳ on_new − always, time | +0.12 [-0.08, +0.32] (mission bootstrap) | | |
| b3_transit | 11.74 s / 2436 B | 11.75 s / 811 B | 15.35 s / 0 B |
|  ↳ on_new − always, time | +0.00 [-0.18, +0.17] (mission bootstrap) | | |
| b3_lookahead | 11.97 s / 2585 B | 11.86 s / 1071 B | 15.91 s / 0 B |
|  ↳ on_new − always, time | -0.12 [-0.31, +0.07] (mission bootstrap) | | |
| b3_miss_likelihood | 12.12 s / 2510 B | 12.03 s / 766 B | 15.39 s / 0 B |
|  ↳ on_new − always, time | -0.09 [-0.34, +0.15] (mission bootstrap) | | |
