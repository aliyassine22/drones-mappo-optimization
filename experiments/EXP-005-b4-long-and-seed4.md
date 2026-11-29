# EXP-005: B4 at 5e6 steps (convergence check) and B6/B7 seed 4 (owed from EXP-001)

- Date / author: 2026-11-29, implementation agent. Written **before** any run. QA deferred (D-016).

## Part A: B4 convergence (guide 7.1)
- **Question:** does B4 keep improving beyond 2e6 joint steps, and does it approach G1 (13.05 s)?
- **Setup:** B4 (`configs/b4_mappo.yaml`), seed 0, budget **5e6** joint steps, standard task, snapshots every 10 updates. Evaluate `final.pt` on validation (sampled and mode).
- **Analysis (descriptive, one seed):** learning-curve slope over the last 50 updates, and the validation capped time against B4 at 2e6 (seed 0: EXP-001) and G1. No claim is made from one seed.

## Part B: B6 and B7 seed 4
- **Purpose:** complete 5 seeds for B6/B7 (D-008 left them owed; needed before any G2-vs-B7 claim).
- **Setup:** identical to EXP-001 (standard task, 2e6, setting E), seed 4, evaluated on validation. The runs come from the launch commit, not b3bd823; the comparison needs the golden-parent check at QA time.

## Results / Interpretation / QA
(to be filled)
