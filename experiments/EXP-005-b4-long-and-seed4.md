# EXP-005: B4 at 5e6 steps (convergence check) and B6/B7 seed 4 (owed from EXP-001)

- Date / author: 2026-11-29, implementation agent. Written **before** any run. QA deferred (D-016).

## Part A: B4 convergence (guide 7.1)
- **Question:** does B4 keep improving beyond 2e6 joint steps, and does it approach G1 (13.05 s)?
- **Setup:** B4 (`configs/b4_mappo.yaml`), seed 0, budget **5e6** joint steps, standard task, snapshots every 10 updates. Evaluate `final.pt` on validation (sampled and mode).
- **Analysis (descriptive, one seed):** learning-curve slope over the last 50 updates, and the validation capped time against B4 at 2e6 (seed 0: EXP-001) and G1. No claim is made from one seed.

## Part B: B6 and B7 seed 4
- **Purpose:** complete 5 seeds for B6/B7 (D-008 left them owed; needed before any G2-vs-B7 claim).
- **Setup:** identical to EXP-001 (standard task, 2e6, setting E), seed 4, evaluated on validation. The runs come from the launch commit, not b3bd823; the comparison needs the golden-parent check at QA time.

## Results (descriptive; deferred QA, D-016: **PASS WITH NOTES**, see QA below)
Modal T4, commit 158a0e3. Validation split, standard task. Part A cost about $0.63, Part B about $0.59.

**Part A: B4 (MAPPO) at 5e6 joint steps, seed 0** (428 updates)
| | sampled capped time | sampled detection | mode capped time | mode detection |
|---|---|---|---|---|
| B4 seed 0 at 2e6 (EXP-001) | 22.79 s | 0.735 | 26.49 s | 0.626 |
| **B4 seed 0 at 5e6** | **20.22 s** | **0.805** | 20.09 s | 0.804 |
| G1 Expected-Detection Reward (EXP-002, 4-seed mean, 2e6) | 13.05 s | 0.957 | 13.13 s | 0.956 |
- Training curve (training rollouts, 10-update moving average): 23.66 s at update 150, 21.34 s at the end; slope over the last 50 updates +0.81 s per 100 updates (flat).
- Reading (**one seed**, no claim): 2.5× more training improves B4 by about 2.6 s and closes the sampled/mode gap, but B4 levels off about 7 s behind G1. Caveat: with the learning-rate and entropy schedules tied to the budget, the 5e6 run is a different run, not a continuation of the 2e6 run. More training alone does not appear to explain G1's gain.

**Part B: seed 4**
- B6 (MAPPO + Entropy Shaping) seed 4: 22.71 s, detection 0.737 (sampled). Over 5 seeds (EXP-001 seeds 0–3 + this run): 23.02 ± 0.70 s.
- B7 (MAPPO + COMA Baseline) seed 4: 24.71 s, detection 0.707 (sampled). Over 5 seeds: 22.70 ± 1.34 s.
- These runs come from commit 158a0e3, not b3bd823. A formal 5-seed comparison with B4 needs the golden-parent check at QA (B6/B7 code paths are unchanged since b3bd823; verify at QA).

## QA
Deferred review (D-016): **PASS WITH NOTES**, docs/qa/QA-EXP003-004-005-deferred-2026-11-30.md. Behaviour is identical at b3bd823 and 158a0e3 (QA fingerprints), so combining seed 4 with EXP-001 is valid descriptively. A formal 5-seed B6/B7-vs-B4 comparison still needs `eval.compare` support for 158a0e3 (B5–B7 golden fingerprints). Summary: `results/exp005/summary.json`.
