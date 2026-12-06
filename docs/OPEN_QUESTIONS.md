# Open questions

| ID | Where | Question | Provisional choice | Needed by |
|---|---|---|---|---|
| OQ-9 | §4.1, §5.2, §6.2 | (from AUDIT D4) The belief updates need `(source, stamp)` records, but the old cell-map radio keeps only the max stamp per cell, and `VecSearch(event_radio=False)` is the default. | The Channel always tracks records internally for the belief code; the `event_radio` flag only controls what the API exposes | Phase 2/3 |
| OQ-10 | §6.1, §6.2 | The guide describes one particle set per mission with four weight vectors. Resampling a set shared by all viewers would make a drone's local belief depend on scans it has not received (through which particles survive), which breaks the decentralization rule. | All viewers start from the same prior draw; each viewer then resamples its own copy with its own random stream. Costs 4x particle memory | Phase 3 (needs the user's view). **Resolved: accepted by the user (2026-11-24)** |
| OQ-11 | §6.3 | The decay of the actor's scan-recency map is not given. | exp(-age/17) steps, the freshness constant of the old greedy baseline | Phase 4 |
| OQ-12 | §6.3 item 4 | Teammate positions with age need position headers, which the radio does not carry. | Channel omitted (4 actor channels), as the guide allows; revisit with G3 | G3 |
| OQ-13 | §6.1 | Uniform drift particles weighted by the estimate likelihood start with a low ESS: 37% of missions resample in the first step. | Draw drifts directly from the truncated normal (same distribution, uniform weights). The literal version is kept behind `drift_sampling="prior"` and tested to agree | Phase 3 |
| OQ-14 | §7, §9.2 | The training radio distribution is not given. | Uniform over the five conditions, drawn per mission | Phase 4 |
| OQ-15 | §9 | Evaluation action rule (mode or sampled actions) is not given. | Report both on validation; choose once, before the test splits, and apply to all methods | Phase 4. **Resolved by D-004** (sampled primary, mode secondary) |
| OQ-16 | §7 (B7) | "Learned counterfactual baseline per agent (marginalize own action with the critic's Q)" leaves the Q targets open. | Q(s, a) is regressed on the lambda-return of the shared reward; advantage = Q(s, a) minus the policy-weighted Q over the own action | Phase 4. **Resolved: amended by D-006** (λ-return minus the policy-weighted Q) |
| OQ-17 | §6.3 | The guide's belief channel is a normalized histogram (about 0.005 per cell), far below the other channels (up to 1). The first B4 pilot ignored its belief (action-distribution change 0.002 total variation when the belief was replaced). | The grids stay as defined; the networks apply log1p(196 p) to belief channels. One fixed choice, not tuned, for every method | Phase 4, needs the user's view. **Resolved: accepted by the user (2026-11-24)** |
| OQ-8 | §7 (B6) | (Gate 0 note 4) Should the potential be zero at termination? | Yes, masked by default (`shaping_mask_terminal: true`); the unmasked version stays available | Phase 4, needs the user's view. **Resolved: accepted by the user (2026-11-24)** |
| OQ-18 | §8 (G1), D-008 | Seeds for G1 and later increments: the guide asks for 5; EXP-001 analysed 0–3. B4 has 5 finished seeds (0–4), so G1 can be compared on either. | Seeds 0–3 (matches the main EXP-001 table and saves about 20% compute); 0–4 if the user wants the guide's 5 | **Resolved 2026-11-28 (D-010): seeds 0–3** |

## Follow-ups from Gate 1 QA (non-blocking)
- The guide still contains claims contradicted by D1 (4.3 and 13.10: old actors receive `w.team`) and D2 (4.1: bursts cannot coincide). The guide owner should decide whether to amend it.
- QA r2: `continue_mappo.py:19` hard-codes 40 updates, while AUDIT section 2 gives 18 for both files; section 3's list of feature inputs is incomplete; D2 omits `burst5` (3.1e-4).
- Still without an answer in guide v1.1, carried over from the Gate 0 QA report (notes 1, 3 and 4): survival weighting of the G1 losses, whether G2's single head sees drone ID, and masking B6's shaping term at termination. Needed at G1, G2 and Phase 4. **Resolved:** G1 survival weighting by D-011, G2 drone ID by D-015, B6 masking by OQ-8 (accepted 2026-11-24).

## Follow-ups from Gate 2 QA (non-blocking)
- Done first in Phase 3: tests comparing observation values (and received rows) with the environment state, and detection at step 100 labelled termination in the wrapper.
- Still open: tests of the `info` contents; the link_up test should loop over all slots; `obs["received"]` shares memory with `info["delivered"]`; exact split ranges in the splits test; a PyBullet collision test; action shape and range validation before G3; `configs/` and a call to `assert_train_ids` in the trainer (Phase 4); training must not bootstrap at step 100, and `dones` merges detection, crash and timeout.

## Follow-ups from Gate 3 QA (non-blocking)
- GPU beliefs are not bit-deterministic (`scatter_add_`, 6e-8): run leakage tests on CPU and decide on `torch.use_deterministic_algorithms` for training.
- Guide 6.1 and 6.2 describe one shared particle set; OQ-10 changes that after a resampling. The guide text should be amended by its owner. Local-global differences include resampling noise (a noise floor for `TV_i` in G5a).
- `test_networks_inputs_do_not_depend_on_the_true_target_or_drift` perturbs state only after the rollout.
- Hard variant (Phase 4): the report sigma, radius and target count are constants in `belief/particles.py` and `sim/`; they need configuration. **Resolved:** the hard variant is configured and was run in EXP-004.
- `resample_log` grows without bound; resampling is 32% of missions in rollouts that never detect (G1).

## Accepted by the user (2026-11-24)
OQ-8 (B6 potential is zero at termination), OQ-10 (per-viewer resampling), OQ-11 (recency decay 17), OQ-12 (no teammate-position channel) and OQ-17 (log1p belief rescaling) were accepted as provisional choices. Not asked yet: OQ-13 to OQ-16, and the Gate 0 notes on G1 survival weighting and G2's drone ID (needed at G1 and G2). **Resolved:** OQ-15 by D-004, OQ-16 amended by D-006, G1 survival weighting by D-011, G2 drone ID by D-015.

## Follow-ups from EXP-001 pre-run QA (non-blocking)
- compare does not refuse manifests marked git_dirty (the queue guard already refuses a dirty tree).
- Two evaluation ledgers exist (repo results/ and the Drive run root); unify before any test split is used.
- Learning curves should come from evaluating the saved snapshots on fixed validation missions, not from training-rollout statistics.
- No mode-action comparison table is produced by compare (mode evaluations are saved per run).
- Policies receive the whole env object; add a restricted view and a scripted-policy leakage test.
- If the old notebook-01 token-URL cells were run on Colab, the token may sit in that (ephemeral) VM's reflog; rotating it is the safe option.

## Follow-ups from Gate 4 (standard task) QA, attempt 1 (non-blocking notes)
- Notes 1, 2, 4, 5, 6, 7 applied in EXP-001 (wording, B7 seed comparison, scripted interval caveat, detection vs scripted, B6 seed-4 update count, ledger and raw-file hashes). Note 8 (paired-by-seed B6 mode interval) left as QA reported it; the pre-registered interval is the one reported. Note 9 (B4 seed SD) recorded under Limitations.
- Deferred-item safety (QA): the hard task is needed before G3/G5 are judged; B6/B7 seed 4 before any G2 claim against B7; the 5e6 check because B4 is not converged at 2e6. **Resolved:** done (hard task EXP-004; 5e6 check and B6/B7 seed 4 EXP-005).

## Follow-ups from Gate 4 (standard task) QA, attempt 2 (non-blocking)
- `experiments/learning_curves.py` has no test.
- Learning curves still come from training rollouts; evaluating snapshots on fixed validation missions is still a follow-up.

## Follow-ups from G1 QA, attempt 2 (non-blocking)
- Before the G2 comparison: compare.py maps each method label to its expected flags (checked in `load()`), and `--parent-commit` accepts only commits that have a recorded golden fingerprint; both with tests. **Resolved:** the compare flag check is in place (`LABEL_FLAGS` in eval/compare.py).
- Before any test-split evaluation on Modal: merge the per-run evaluation ledgers and check them.
- Gradient-variance proxy (EXP-002) still owed: run on Modal with B4's final.pt uploaded.

## Follow-ups from the QA of EXP-003 to EXP-008 (2026-11-30 / 12-01)
- G2: four additional tests (w_T use, per-drone value-loss scale and weighting, critic belief rescale, done flags at crashes) before G2 is ever revived or stacked.
- EXP-005: a formal 5-seed B6/B7-vs-B4 comparison needs B5–B7 golden fingerprints for 158a0e3 in compare.GOLDEN_PARENTS; multi-seed long B4 runs are still owed.
- EXP-006: the header assertion in test_rl_eval_evaluates_the_requested_variant is vacuous (the spy is what catches the mutant).
- EXP-007: a test that B2 Greedy ignores received reports (QA mutant P15); a fair radio-off design for the scripted references (fixed sectors) when the paper reports their penalties; learned baselines and G3 on the private variant (budget).
- EXP-008: ~~separate γ = 1 from the time cost~~ done in EXP-010: the time cost alone reproduces the gain, and γ = 1 alone was worse at 2e6 steps; compare.py mutants (the g1t label enforcing γ / time_cost / flags) survive; the possible far-target detection cost (−0.029) needs checking with a second analysis.
- Still owed overall: G1/G1-T test-split evaluation (once, at the end); gradient-variance proxy (needs B4 final.pt on Modal); ~~G1-T on the hard task~~ done in EXP-009 (inconclusive; longer hard-task training for G1 and G1-T is owed).
- EXP-009/010 QA notes: arm A (γ = 1 only) and hard-task G1-T were still improving, so a longer budget could change both readings; the comparison manifests record a dirty tree (tables verified byte-identical).

## G3 (EXP-012), provisional choices
- OQ-G3-1: payload of a sent packet. The guide says "up to 2 newest unsent records"; EXP-012 keeps the parent's packet (whole ring of 8 records plus the private report). Always-send then equals the parent environment exactly, so G3 versus its parent isolates the send decision and the credit. The guide's payload would also make a record sent into a blocked slot lost for good, which is a second change to the channel. Revisit if G3 is kept and a byte-budget study (RQ2) follows.
- OQ-G3-2: U*(a, j) places drone j at pos_j + 1.7 m · dir(a) (the commanded step; the measured steady step is about 1.6 m). Bytes are charged whenever a drone sends, on both out-links, including blocked links and radio `off`.
- OQ-G3-3: pre-run measurement (local CPU, untrained actor, 64 private missions): the delivery gain is non-zero in about 4% of drone-steps, with |gain| at or below 1e-5 at the 99th percentile, while one send costs 8e-4 at lambda = 1e-5. Early in training the credit is almost all byte cost. lambda stays at the pre-registered guide default (not tuned).

## Follow-ups from the QA of EXP-012 (2026-12-06, PASS WITH NOTES)
- Tests to add before any reuse of the G3 code (lambda / w_C tuning, G4 communication head, G6): exactness test with the packet cut at step 1 (report removal); an end-to-end brute-force credit reference (QA's scratch brute.py is the model); silent-drone test also checking channel.sent; trainer wiring tests (r_i = w_T r~ + w_C C_i sign and weight; credit on the post-step observation before resampling). Only 9 of 21 QA mutants were caught.
- Make the full test suite green before the next paid batch (EXP-012 launched from a commit with two outdated failing tests; results unaffected).
- G3 vs G3a differ in three ways (message-value term, byte cost, per-drone critic); a cleaner attribution would need an arm with the byte cost only.
