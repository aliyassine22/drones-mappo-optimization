# EXP-013 Hand-written send rule: a baseline for G3 Communication Credit

- **Date:** 2026-12-06. **Type:** evaluation only (no training). **Requested by the user** ("can you do it using the handwritten script so that we can have a baseline to compare to? ... directly send it to Modal", no QA).
- **Question:** does G3's learned "when to talk" beat a simple hand-written rule?

## Rule (`baselines/send_rules.py`, `on_new`)
- Send at the first step, to share the drone's own private report.
- Afterwards, send only when the drone has scanned since its last send, i.e. when it holds a scan record its teammates may lack.
- The rule uses only what the drone itself knows.

## Evaluated (private-reports variant, validation 1,000 missions × 5 radios)
- Learned actors from EXP-012 with the rule instead of their own sending, seeds 0–3, sampled actions:
  - the G1-T parent (trained always sending);
  - G3 (trained with its learned send head).
- Scripted references with the rule: B2 Radio-Aware Greedy and B3 Transit, Lookahead and Miss-Likelihood. Their always-send numbers are the EXP-012 scripted results; an `always` rule reproduces those exactly (test).
- Scripted references with `never` (radio silent) for the same four policies.

## Comparison (descriptive, plus the same two-level bootstrap as EXP-012)
- Time and bytes per mission:
  - G3 (learned send) against G1-T with `on_new`;
  - G3 with `on_new` against G3 with its learned send.
- No keep/drop decision is attached: this is a reference point for G3, not an increment.

## Results
**Run:** Modal, commit `3d565e1`, 7.5 min wall time. 8 GPU evaluations plus 2 CPU scripted runs, all with return code 0; about $0.5. Analysis: `experiments/exp013_analysis.py` → `results/exp013/analysis.md`. Bytes are per mission, averaged over all five radios, including off.

| Policy (private variant, sampled, seeds 0–3) | Time per seed (s) | Mean | Bytes | Found |
|---|---|---|---|---|
| G1-T, always sends (EXP-012) | 8.33 · 8.43 · 8.34 · 8.40 | 8.38 | 1,246 | 0.995 |
| **G1-T + hand-written on_new rule** | 8.48 · 8.54 · 8.47 · 8.48 | **8.49** | **428** | 0.995 |
| G3, learned send (EXP-012) | 8.60 · 8.51 · 8.56 · 8.62 | 8.57 | 807 | 0.993 |
| G3 actor + on_new rule | 8.74 · 8.58 · 8.67 · 8.72 | 8.68 | 448 | 0.993 |

**Comparisons** (two-level bootstrap; first − second):
- G3 learned send − G1-T with on_new:
  - time +0.08 s [−0.08, +0.24], 0/4 seeds lower;
  - bytes **+378 [+321, +438]**, 0/4 seeds lower.
- G1-T with on_new − G1-T always:
  - time +0.12 s [+0.00, +0.24];
  - bytes **−818 [−890, −750], 4/4** (−66%).
- G3 actor with on_new − G3 learned send:
  - time +0.11 s [−0.04, +0.26];
  - bytes −359 [−418, −303], 4/4.

**Scripted references** (time / bytes; on_new − always by mission bootstrap):

| Policy | always | on_new | never |
|---|---|---|---|
| B2 Radio-Aware Greedy | 13.71 s / 2,755 | 13.83 s / 766 (+0.12 [−0.08, +0.32]) | 16.62 s / 0 |
| B3 Transit | 11.74 s / 2,436 | 11.75 s / 811 (+0.00 [−0.18, +0.17]) | 15.35 s / 0 |
| B3 Lookahead | 11.97 s / 2,585 | 11.86 s / 1,071 (−0.12 [−0.31, +0.07]) | 15.91 s / 0 |
| B3 Miss-Likelihood | 12.12 s / 2,510 | 12.03 s / 766 (−0.09 [−0.34, +0.15]) | 15.39 s / 0 |

## Reading
- A one-line hand-written rule ("send at the start, then only after a new scan") removes about two-thirds of the radio traffic. For every policy tested, the time change is small or not detected; the largest is +0.12 s for the G1-T drones.
- **G3's learned send rule is dominated by this rule:** it sends 378 more bytes per mission and is not faster. The learned communication credit, at its untuned defaults, adds nothing over common sense. This supports the EXP-012 drop decision.
- Communication still matters for the scripted policies: silencing the radio costs 3.3–3.9 s against always-send.
- Caveats:
  - evaluation only, on validation, with seed-0-to-3 actors trained under always-send (G1-T) or under G3's own rule;
  - no QA (user decision, short on time);
  - scripted intervals ignore seed variance (deterministic policies).
