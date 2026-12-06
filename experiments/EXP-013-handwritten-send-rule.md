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
(pending)
