# EXP-004: Hard task: baselines B1–B7 and G1 (Phase 4 part 2, plus G1 transfer)

- Date / author: 2026-11-29, implementation agent. Written **before** any run. **QA is deferred** at the user's request (D-016): runs are launched now and reviewed before any result is reported.
- Commit: recorded in every run's manifest (the launch commit).

## Question
On the hard variant (guide 7.2: scan radius 2.4 m, report σ 9.0; one target), how do the baselines (B1–B7) and G1 perform? Is communication measurably useful there? Guide 7.2: if `off` is not clearly worse than `reliable` for B3, record that communication cannot be shown to matter.

## Fixed setup
Same as EXP-001/EXP-002:
- setting E, seeds 0–3, 2e6 joint steps (survival-weighted for G1), `difficulty: hard`;
- configs `configs/*_hard.yaml`;
- training radios uniform;
- validation split (1000 missions × 5 radios), `final.pt`, sampled primary, mode secondary;
- scripted references B1–B3 evaluated on the same hard missions.

## Comparisons (pre-registered)
- B5, B6, B7, G1 vs B4 (hard): two-level bootstrap; claim = 95% interval on the improving side and 4/4 seeds.
- Per radio, exploratory: `off` vs `reliable` for B3 and for B4/G1 (mission-level, paired by mission).

## What would count against the setup
KL ≥ 0.03, NaNs, entropy below 0.1 before half of training; B4 not beating B1 on capped time is investigated before reporting.

## Results / Interpretation / Decision / QA
(to be filled after the runs and the deferred QA)
