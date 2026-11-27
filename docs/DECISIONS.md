# Decisions log

One line of rationale per decision. Newest last.

| ID | Date | Decision | Who | Rationale | Used by |
|---|---|---|---|---|---|
| D-001 | 2026-11-27 | Training setting for every learned method: EXP-000 candidate **E** (4 minibatches, lr 1e-3; other settings guide §12) | User | EXP-000's pre-written rule screened on KL only and provisionally picked B. The spec's Gate 4 (written before EXP-000) also requires clip fraction 0.05–0.3, which B misses on both seeds (0 updates in band) and E meets. This is a **rule change made after seeing results**, recorded openly. Same setting for B4–B7 and all later increments; B5–B7 are not tuned separately (guide OQ-1 allows one tuning, applied to all) | EXP-001 onward |
| D-002 | 2026-11-27 | Experiment hold lifted for EXP-001 only (B4–B7, 5 seeds, standard task) | User | User asked for the full-budget runs | EXP-001 |
| D-003 | 2026-11-27 | Compute: Google Colab GPU, outputs on Google Drive, resumable | User | User choice; Modal $7 does not cover the table | EXP-001 |
| D-004 | 2026-11-27 | Evaluation action rule (OQ-15), fixed **before** any B5–B7 result is seen: **sampled actions are primary** for every learned method; mode actions are reported as secondary | Implementer, provisional, user may override before results are read | Sampled actions are the policy that training optimizes and the rule EXP-000 already used; with setting E, sampled and mode are close (EXP-000) | EXP-001 |
| D-005 | 2026-11-27 | Training seeds for the final baselines: 0, 1, 2, 3, 4 (pilot seeds 900/901 excluded) | Implementer | Fixed before running; same seeds for every method (guide rule 7) | EXP-001 |
