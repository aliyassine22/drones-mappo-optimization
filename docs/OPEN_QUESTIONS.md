# Open questions

| ID | Where | Question | Provisional choice | Needed by |
|---|---|---|---|---|
| OQ-9 | §4.1, §5.2, §6.2 | (from AUDIT D4) The belief updates need `(source, stamp)` records, but the old cell-map radio keeps only the max stamp per cell, and `VecSearch(event_radio=False)` is the default. | The Channel always tracks records internally for the belief code; the `event_radio` flag only controls what the API exposes | Phase 2/3 |

## Follow-ups from Gate 1 QA (non-blocking)
- The guide still contains claims contradicted by D1 (4.3 and 13.10: old actors receive `w.team`) and D2 (4.1: bursts cannot coincide). The guide owner should decide whether to amend it.
- QA r2: `continue_mappo.py:19` hard-codes 40 updates, while AUDIT section 2 gives 18 for both files; section 3's list of feature inputs is incomplete; D2 omits `burst5` (3.1e-4).
- Still without an answer in guide v1.1, carried over from the Gate 0 QA report (notes 1, 3 and 4): survival weighting of the G1 losses, whether G2's single head sees drone ID, and masking B6's shaping term at termination. Needed at G1, G2 and Phase 4.
