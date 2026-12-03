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

## Results (deferred QA, D-016: **PASS WITH NOTES**, see QA below)
Modal T4, commit 158a0e3 (one commit for all runs and scripted references). Validation split, hard task, sampled actions, seeds 0–3. Wall time 64 min, about $5.72. Tables: `results/exp004/`.

| method | capped time (s) | detection | duplicate rate | coverage |
|---|---|---|---|---|
| B4 MAPPO | 36.37 ± 0.26 | 0.422 ± 0.008 | 0.229 | 24.8 |
| B5 IPPO | 36.70 ± 0.39 | 0.419 ± 0.012 | 0.192 | 26.1 |
| B6 MAPPO + Entropy Shaping | 36.78 ± 1.04 | 0.421 ± 0.026 | 0.199 | 26.4 |
| B7 MAPPO + COMA Baseline | 36.85 ± 0.78 | 0.415 ± 0.030 | 0.228 | 26.6 |
| **G1 Expected-Detection Reward** | **26.33 ± 0.28** | **0.730 ± 0.005** | 0.112 | 39.8 |
| B1 Sweep | 36.27 | 0.516 | 0 | 46.4 |
| B2 Greedy / B2r Radio-aware Greedy | 33.59 / 33.76 | 0.509 / 0.500 | | |
| B3 CEM-tuned Scripted (transit / lookahead / miss-likelihood) | 26.44 / 26.84 / 26.43 | 0.753 / 0.732 / 0.746 | | |

- **G1 − B4: −10.05 s [−10.98, −9.11], 4/4; detection +0.307 [0.285, 0.330], 4/4.** This meets the claim rule (QA PASS WITH NOTES).
- B5/B6/B7 − B4: +0.33, +0.40, +0.48 s; every interval includes zero; no claim.
- **Pre-registered check failed:** B4 does not beat B1 Sweep on capped time (B4 − Sweep = +0.10 s [−1.02, 1.19]), and Sweep detects more often (0.516 vs 0.422, interval excludes zero). Investigation:
  - PPO training is stable: KL about 0.005, clip fraction 0.056–0.067, no entropy collapse.
  - Hard missions last longer, so 2e6 joint steps give only 101–103 updates (standard task: 148–157).
  - B4's training curve is still falling at the end (slope −0.8 to −3.7 s per 100 updates).
  - B4's critic explains only about 20% of the return variance (EV 0.18–0.21), against 0.99 for G1.
  - Reading: **not broken** is supported (QA: B4 code identical to the approved version; G1 reaches CEM level through the same hard-task pipeline; B5–B7 land in the same place). **Undertrained and noise-limited is a hypothesis, not a finding.** It rests on negative end slopes (partly forced by the learning-rate decay), the analogy with EXP-005, and the low critic EV (0.18–0.21).
- Minor diagnostic flags (from `eval.compare`): EV not rising for b4_hard seed 1 and b6_hard seed 2; mean clip fraction 0.047–0.050 for g1_hard seed 0 and b7_hard seed 3, at the band edge.
- **Communication check (guide 7.2), exploratory:** capped time with the radio `off` minus `reliable`:
  - B3 transit −0.13 s, lookahead +0.15 s, miss-likelihood −0.06 s;
  - B2r Radio-aware Greedy +1.15 s;
  - G1 +0.48 s; B4 −0.01 s.
  - Reading: by guide 7.2's B3 criterion, **communication cannot be shown to matter on the hard task** (all three B3 intervals include zero). For G1 the effect is **weak, not absent**: +0.48 s, two-level [−0.18, 1.13], detection −0.027. Radio-aware Greedy is clearly hurt: +1.15 [0.69, 1.63]. By D-017, G3 is not justified on this task as it stands.
- G1 vs B3 CEM-tuned Scripted on the hard task: **indistinguishable in capped time** (26.33 s vs 26.43–26.84 s; intervals about ±1 s), but G1 detects slightly less than B3 transit: −0.024 [−0.046, −0.001].

## Interpretation / Decision
- G1's gain holds on the hard task (−10.05 s [−10.98, −9.11], 4/4; QA-verified). The learned baselines B4–B7 cannot be told apart and do not beat Sweep at 2e6 steps.
- Communication cannot be shown to matter by the guide's criterion, so the hard task is not a test bed for G3; the private-reports variant (EXP-007) was built for that.
- Decision: the hard-task baselines are recorded (Phase 4 part 2 done); G1's hard-task result enters the paper with the wording above.

## QA
Deferred review (D-016): **PASS WITH NOTES**, docs/qa/QA-EXP003-004-005-deferred-2026-11-30.md. Notes applied: B4 − Sweep sign, hypothesis wording, G1-vs-CEM wording and detection, G1 communication qualifier.
