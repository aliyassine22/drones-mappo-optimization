# EXP-006: Model-mismatch robustness (evaluation only)

- Date / author: 2026-11-30, implementation agent. Written **before** any run. QA follows the runs (D-016 practice; user go-ahead in chat).
- Question: G1's reward and every policy's belief assume the simulator's exact sensor and target model. **Does G1's advantage survive when the true world differs from that model?** This is the main real-world-relevance check (real sensors and targets never match the model exactly).

## Design
No retraining. Trained policies are evaluated in **mismatch variants**, where only the true world changes and every belief, policy and reward model still assumes `standard` (`sim/constants.py`, `belief = "standard"`):
| variant | true world | model assumes |
|---|---|---|
| mm_pd60 | detection probability 0.60 | 0.75 |
| mm_r30 | scan radius 3.0 m | 3.4 m |
| mm_sigma9 | report noise σ 9.0 m | 6.8 m |
| mm_drift2 | drift range ±0.19 m/step (2×), beyond the prior's box | ±0.095 |

- Policies:
  - G1 Expected-Detection Reward, seeds 0–3 (EXP-002 final checkpoints);
  - B3 CEM-tuned scripted (3 variants), B1 Sweep, B2/B2r Greedy (scripted). The CEM policies now take the **assumed** scan radius from the model, not the true one; for standard/hard nothing changes;
  - B4 MAPPO at 5e6 steps, seed 0 (EXP-005), descriptive only. The EXP-001 B4 2e6 checkpoints are not available in the cloud volume.
- Validation split (1000 missions × 5 radios), sampled actions, T4, batch 100.

## Comparisons (pre-registered)
- Primary: **G1 vs the best B3 variant in each mismatch variant**, capped time (mission-level bootstrap, G1 averaged over seeds, as for the exploratory G1-vs-CEM comparison in EXP-002). Reported per variant. "G1's advantage survives" in a variant if G1's mean capped time is not worse than the best B3 by more than 1.0 s, i.e. the upper interval bound of G1 − best B3 is ≤ +1.0 s.
- Secondary: degradation from nominal, i.e. each policy's capped time in the variant minus its nominal standard-task value (EXP-001/002), per policy. Descriptive.
- No change to any trained model and no selection on these results.

## Results (QA pending)
Modal T4 (G1/B4 evaluations) and CPU (scripted), code commits 87f0741 and 0612e54 (scripted_eval only accepted `standard`/`hard` at 87f0741; fixed in 0612e54 and the scripted runs repeated; no effect on the RL evaluations). Validation, sampled. Summary: `results/exp006/summary.json`.

| true world differs by | G1 (4 seeds) | best B3 CEM-tuned scripted | G1 − best B3 [95% CI] | survives (upper ≤ +1.0 s) | B4 MAPPO 5e6, seed 0 |
|---|---|---|---|---|---|
| none (nominal, EXP-002/005) | 13.05 s, det 0.957 | 14.01 s (lookahead) | (EXP-002) | – | 20.22 s |
| detection 0.60 (assumed 0.75) | 15.15 ± 0.32 s, det 0.932 | lookahead | −0.41 [−1.09, +0.28] | yes | 22.54 s |
| scan radius 3.0 m (assumed 3.4) | 15.87 ± 0.23 s, det 0.924 | transit | −0.53 [−1.31, +0.24] | yes | 22.99 s |
| report noise 9 m (assumed 6.8) | 17.94 ± 0.18 s, det 0.887 | transit | −0.58 [−1.23, +0.06] | yes | 25.59 s |
| drift 2× (beyond prior box) | 13.21 ± 0.34 s, det 0.956 | transit | −0.96 [−1.59, −0.33] | yes | 20.56 s |

- **G1's advantage survives in all four mismatch variants:** G1 is never worse than the best CEM-tuned scripted policy, and is better outright under faster drift.
- G1 degrades by +0.2 to +4.9 s from nominal, about as much as the scripted policies that use the same wrong model. Report noise is the most damaging mismatch.
- B4 (5e6, one seed) stays about 7–8 s behind G1 throughout.
- Caveats: evaluation-only (no training under mismatch); one mismatch at a time; no false-alarm sensor model (the environment has none); scripted comparisons are mission-level bootstraps ignoring G1's small seed variance.

## Interpretation / QA
G1's gain is not an artefact of an exactly correct model. It degrades gracefully under realistic model error, comparably to strong scripted policies. QA review pending.
