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

## Results / Interpretation / QA
(to be filled)
