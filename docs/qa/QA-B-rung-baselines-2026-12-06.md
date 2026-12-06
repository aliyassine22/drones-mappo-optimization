# QA verdict: Gate B (EXP-014 baselines at the EXP-012 rungs: re-tuned CEM Lookahead, vanilla MAPPO b4_sf, analysis) + EXP-014 pre-registration - FAIL

Attempt 1. Reviewer: independent QA (did not write the code). Worktree `feat/scalable-teams`, HEAD b5aab7f. Code under review: `git diff 57799cb..b5aab7f`. Spec: D-030; experiments/EXP-014-rung-baselines.md (pre-registration); EXP-012 rules (H1-H4); Gate S2 QA r3. Nothing was run on Modal. runs/ and the Modal volume were not touched. All mutation work was done on scratch copies (`git archive b5aab7f`).

**Summary.** The original 3-drone / 42 m CEM policies are unchanged:
- the same-machine equivalence re-run by QA gives 46/46 identical;
- QA's own wider differential check gives 9/9 identical.

The suite fails only the 6 D-025 goldens. The tuner reads only training missions and uses common random numbers. b4_sf really is B4 on the size-free networks.

Three things block:
1. **The n-drone sector extension has a dead-drone artifact.** When a drone's sector has no cell inside the map, `argmax` over all `-inf` returns cell 0. The drone then flies to the (1.5, 1.5) corner and stays there for the whole mission. This happens in 16% of 6/60 missions with the starting weights, and in up to 100% of them at widths that are inside the CEM bounds. It never happens at 3/42.
2. **The tests are weak.** 18 of 32 QA mutants survive. Survivors include most of the ones the caller named: an off-by-one in the sector formula, a flipped elite sort, the "B4 better" and "CEM better" directions, and several input checks.
3. **The pre-registration is missing interpretation limits** that are needed before the runs.

## Gate criteria

- [x] **Full suite (venv python, HEAD b5aab7f).** 449 collected. **6 failed, all D-025 goldens:**
  - test_g1 b3bd823;
  - test_g1t a44b784;
  - test_g1t_hard 158a0e3;
  - test_g2 flag-off;
  - test_private_reports x2.

  Everything else passes, including tests/test_rung_baselines.py (16).
- [x] **Original 3/42 CEM policies are bit-identical.**
  - `results/exp014/equivalence_head_gate_b.json` vs `results/s2/equivalence_base_42586b6.json`: 46/46 identical (compared by QA).
  - **Re-run by QA:** `s0_equivalence.py` at a clean export of b5aab7f, compared with the base file, gives "46 identical, 0 different".
  - **QA's own differential:** b3_transit, b3_lookahead and b3_miss_likelihood on 200 validation missions x 5 radios x {standard, hard, private}. Each run hashes found, crashed, time, returns, duplicate, searches, coverage, sent, received and duplicate_scans. Base 57799cb vs head b5aab7f: **9/9 identical**.
- [x] **Lazy-setup refactor (reasoned and mutation-checked).**
  - `_setup` runs on the first call. It calls `require_original_team` unless `any_size` is set, so refusal still happens before any action.
  - Array shapes are unchanged at 3/42: `env.drones == 3` and the cell count equals CELLS.
  - The 3/42 branch of `sectors` is the original expression, unchanged. `centers`, `grid` and `index` resolve to CENTERS, GRID and `cell_index` when `arena.original` is true.
  - Order of operations is unchanged: Transit allocates `last` and then calls `super`, and `log_evidence` is already set by then.
  - BeliefSearch, ReportSweep and FixedScan are untouched.
  - M28 (setup on every call) and M29 (refusal skipped) are both caught, also with the goldens deselected.
- [ ] **Extended Lookahead correctness at other sizes.**
  - **Correct:**
    - No 42 m constant is left on the extended path. CENTERS, GRID and `cell_index` are used only behind `arena.original`. The 1.85 m, 13 m and (d-3)/6 terms are physical, not tied to area.
    - QA checked every n in 1..8 with L in {36, 42, 48, 54, 60, 72} and width in {0.5, 2.5, 5, 8}:
      - every cell belongs to exactly one drone;
      - the band index is non-decreasing in x, so drone i is left of drone i+1, consistent with `sim.team.starts`, which is increasing in x;
      - the boundaries are centred on the report.
    - **Information rules:** an access-logging proxy shows the policy reads only `drones`, `flight` (own position and velocity rows), `forecast_view`, `report_view`, `remote` (delivered records), `n` and `t`. Flipping `team`, `team_stamp` and `own`, and making `target()` raise, leaves actions identical at 6/60.
  - **Not correct (blocking 1):** sectors can be empty; see below.
- [x] **CEM tuner design.**
  - Missions come only from `sample_train_ids`, with `assert_train_ids` at both draw points. M04 and M05 (validation ids) are caught.
  - Common random numbers: all candidates in a generation share ids and radios. With identical weights QA got identical scores (13.973 s for 6 copies). M09 is caught.
  - Candidates are clipped to bounds that match the old `lookahead_search.py`; the start weights are inside them.
  - Elite = best 6 by ascending capped time. New spread = max(elite std, 0.55 x old).
  - Finalists = start + 8 generation means, chosen by argmin on 1000 fresh training missions.
  - Seeded by SeedSequence([872, n, L]); the test checks reproducibility.
  - The objective `time * 0.5` equals `Outcome.capped_seconds` (STEP_SECONDS = 0.5), which is the evaluation metric.
  - The log keeps every candidate, score, id, radio and the git state.
  - **Leakage:** no path to validation or test. The seed and the procedure are fixed in the pre-registration, and the weights are committed before validation.
  - **Adequacy:** the budget is about 30 times the old search (3 x 8 x 32, selection on 200). It optimises the evaluation metric directly, which favours the baseline. It is adequate for a tuned baseline once blocker 1 is fixed. (While the dead-drone artifact exists, the search is forced to trade the inner sector width against keeping drones alive, so it is not a fair tuning.)
  - **Cost:** about 10 s per candidate x 128 missions at 6/60 on this laptop, with other jobs running. That is about 32 min of generations plus about 12 min of selection at 6/60.
- [x] **b4_sf = vanilla MAPPO.**
  - Config: base.yaml PPO settings, gamma 0.995, budget 2e6. Flags are only `actor.no_drone_id`, `critic.pooled` and `net.size_free`; no G1 or G1-T flags.
  - `Trainer.g1` is False, so the budget counts actual steps (algos/mappo.py:258 and 530), rollouts terminate on detection, and the reward is the sparse B4 reward (COST = 0.001).
  - The test trains it at 5/54 with the size-free actor and critic.
  - Modal `run_rung` builds the command from `CONFIGS["b4_sf"]` with `--drones/--size` and adds `--init-from` only for g1t_sf_ft.
  - compare: `EXP012_LABELS` and `LABEL_FLAGS` updated; `LABEL_SETTINGS` has gamma 0.995, budget 2e6 and freeze 0; `check_exp012_run` refuses an init source and a rung mismatch.
- [ ] **exp014_baselines rules and checks.**
  - **Matches the pre-registration:**
    - F vs B4 uses the two-level bootstrap and `claim_supported` with `seeds_agreeing` (4 of 4 F seeds, or with 2 B4 seeds both of them, ceil(0.8 k)).
    - F vs CEM uses the mission-level paired bootstrap of the seed mean plus the all-seeds rule, in both directions.
    - F input checks reuse `exp012_transfer.load_rung`.
    - B4 checks: done.json vs checkpoint, budget, rung, method, exact flag set, no init_sha256, full split, actions, seed.
    - CEM checks: rung, full split, and the rung weight file in `policy_files`.
    - Same ids and radios are required across F, B4 and CEM.
  - **Gaps:**
    - (a) B4 gamma, `init_from` and `actor_freeze_updates` are not checked. The pre-registration says gamma = 0.995, and compare checks it.
    - (b) "B4 better" requires both `i_b.low > 0` and a second, separate bootstrap of B − F to lie below 0. That is slightly stricter than the record's wording and not tested.
    - (c) Most of these rules and checks are not covered by any test that can fail (blocker 2).
- [ ] **Tests are meaningful.** 14 of 32 QA mutants caught; table below.
- [ ] **Pre-registration complete.** It is mostly complete:
  - question, baselines, CEM procedure, evaluation, rules, multiplicity;
  - F − B4 confounds (reward, pre-training, budget);
  - Gate S caveat;
  - seed and budget decision deferred to the user after pilots.

  Missing items: see blocker 3.
- [x] **Research hygiene.** D-030 is recorded. The record is written before any CEM tuning, B4 training or EXP-014 evaluation. results/exp012 holds only gate_s_*, with no Z or F evaluation. No result is claimed.

### Mutation results (scratch copy of b5aab7f; tests/test_rung_baselines.py plus the listed related tests)

| id | mutant | result |
|---|---|---|
| M01 | general sector offset `(k - (d-1)/2)` (off by one) | **SURVIVED** |
| M02 | sector spacing `w` instead of `2w` | **SURVIVED** |
| M03 | band order reversed | caught |
| M04 | tuner generations draw validation ids (assert removed) | caught |
| M05 | tuner selection on validation ids (assert removed) | caught |
| M06 | elite sort direction flipped (`argsort(-s)`) | **SURVIVED** |
| M07 | finalist argmax | caught |
| M08 | spread without the 0.55 floor | **SURVIVED** |
| M09 | no common random numbers | caught |
| M10 | `cohort[0] = mean` removed | **SURVIVED** |
| M11 | B4 flag-set check removed | **SURVIVED** |
| M12 | whole B4 config check removed | caught |
| M13 | CEM rung-weights check removed | caught |
| M14 | F-vs-B4 claim direction flipped | caught |
| M15 | `B4_better` always False | **SURVIVED** |
| M16 | `B4_better` uses F's seed count and direction | **SURVIVED** |
| M17 | F-vs-CEM "all seeds" -> "any seed" | **SURVIVED** |
| M18 | CEM-better "all seeds" -> "any seed" | **SURVIVED** |
| M19 | same-missions/radios check removed | **SURVIVED** |
| M20 | B4 checkpoint vs done.json check removed | **SURVIVED** |
| M21 | B4 header rung/full-split check removed | **SURVIVED** |
| M22 | CEM header rung/full-split check removed | **SURVIVED** |
| M23 | F-vs-CEM on seed 0 instead of the seed mean | **SURVIVED** |
| M24 | `policy_key` not rung-specific in `evaluate_policy` | caught |
| M25 | weight path ignores the size | caught |
| M26 | 42 m `cell_index` on the extended path | **SURVIVED** (runs silently with wrong midpoint cells) |
| M27 | `require_supported_map` removed | **SURVIVED** (the "refuses other tasks" test calls VecSearch, not the policy) |
| M28 | Transit `_setup` on every call | caught (also with the goldens deselected) |
| M29 | original refusal skipped | caught |
| M30 | compare `b4_sf` gamma setting removed | **SURVIVED** |
| M31 | b4_sf.yaml with gamma 1.0 | caught |
| M32 | compare init check accepts an init on b4_sf | caught |

## Blocking issues (must fix before PASS)

1. **Empty sectors leave a drone dead at the rungs.**

   In `LocalSearch.sectors` (general branch), the boundaries `report_x + 2w(k - (n-2)/2)` can fall outside the map. When they do, a drone's band holds no cell. `np.where(valid, score, -inf).argmax(-1)` then returns 0, so `goal = centers[0] = (1.5, 1.5)` for the whole mission. Confirmed on 6/60 missions 20000012, 20000028, 20000033 and others. The goal stays at (1.5, 1.5) at every step. Drone 0 ends at (2.0, 2.5). Drone 5, on the right side, crosses the map toward the left corner.

   Frequency over 1000 validation missions (share of missions with an empty sector):

   | rung | w = 2.5 | w = 4.09 (start) | w = 6 | w = 8 |
   |---|---|---|---|---|
   | 3/42 | 0 | 0 | 0 | 0 |
   | 4/48 | 0 | 0 | 0.09 | 0.41 |
   | 5/54 | 0 | 0 | 0.38 | 0.88 |
   | 6/60 | 0 | 0.16 | 0.68 | 1.00 |

   The original policy never shows this, so it is an artifact of the extension, not a faithful property of it. It handicaps the baseline and distorts the CEM search, because w also sets the inner sector widths.

   **Smallest fix:**
   - Shift the whole boundary set into the map before banding. Keep the widths; clip the shift so that b_0 >= the first cell centre and b_{n-2} < the last cell centre. If 2w(n-2) exceeds the map, fall back to letting an empty-sector drone choose from all cells.
   - Leave the n = 3 branch untouched so that equivalence still holds.
   - Add a test: at 4/48, 5/54 and 6/60, for widths at LOW[4] and HIGH[4] and for reports at the corners of the report box, every drone's sector is non-empty.
   - State the rule in the EXP-014 record.
   - Re-run the equivalence afterwards. It should stay 46/46, because only the n ≠ 3 branch changes.

2. **Tests that can fail are needed for the surviving mutants.** At minimum:
   - **M01/M02:** check the general branch against hand-computed boundaries. For n = 4 and n = 6 with a known report x and width, check the exact cell counts per band, or that the boundaries sit at the stated formula. Also run the general branch at n = 3 (for example by calling it directly) and compare with left/middle/right. The current test re-implements the formula inside the test.
   - **M06/M08/M10:** check the CEM update on a stubbed `score`, for example score = distance to a known optimum. The new mean must equal the mean of the 6 lowest-score candidates; the spread must equal max(std, 0.55 x old); `cohort[0]` must equal the previous mean.
   - **M15–M18, M23:**
     - add an analysis case where B4 beats F (expect `B4_better` True, `F_better` False);
     - add a case where the F-vs-CEM interval is below 0 but one F seed is above CEM's mean (expect `F_better` False), and the mirror case for CEM;
     - add a case where seed 0 differs from the seed mean in sign.
   - **M11, M19–M22:** refusal tests for:
     - a B4 run with an extra flag (for example `reward.expected_detection`);
     - other mission ids or radios in B4 or CEM;
     - a B4 checkpoint sha different from done.json;
     - a B4 or CEM evaluation at another rung or on a partial split.
   - **Add the missing check (gap a) and test it:** in `load_b4`, refuse gamma ≠ 0.995, a set `init_from` and `actor_freeze_updates` ≠ 0. Better, compare the whole config.json against `config_dict(load_config("configs/b4_sf.yaml"))`, excluding seed, device, drones, size and missions/particles if those are overridden.
   - **M26:** at 6/60, assert that `pol.policy.index(xy)` matches `arena(60).cell_index(xy)` for points beyond 42 m. Or check one `waypoint_score` value against a direct computation.
   - **M27:** `RetunedLookahead(W)` on a hard VecSearch at 42 m with 4 drones. Decide whether that should be refused; the docstring says "standard task only". Then test the policy's refusal directly.
   - **M30:** a compare test where a b4_sf config.json with gamma 1.0 is refused.

3. **Pre-registration additions, before any run.** Add these to the EXP-014 record:
   - (a) **B4 is not converged at 2e6 steps even at 3/42.** EXP-005: +2.6 s gain at 5e6 for one seed; EXP-001 limitation. It will be less converged at the larger rungs, so F vs B4 is a fixed-budget comparison, not a comparison with converged vanilla MAPPO.
   - (b) **The budget units differ.** F's 2e6 (source) and 3e5 (fine-tune) are survival-weighted steps (D-012), so they simulate more actual steps. B4's 2e6 are actual steps.
   - (c) **The empty-sector rule** from blocker 1.
   - (d) **With 2 B4 seeds, the seed level of the two-level bootstrap is very coarse.** It has 3 distinct resampled means and understates the seed variance. Say so as a limitation.
   - (e) **When it was written:** after the Gate S result, before any Z or F evaluation was seen.
   - (f) **The exact "B4 better" rule.** Either drop the second B − F bootstrap from the code (`i_b.low > 0` plus `agree_b` reaching ceil(0.8 x B4 seeds)), or state that both are required.

## Non-blocking notes

- `require_supported_map` refuses only "non-standard and size ≠ 42". So the extended Lookahead runs on hard or private at 42 m with n ≠ 3 drones. In private, the sectors are per-drone and need not partition. The docstring says "standard task only". Either tighten it or document it. (Not used in EXP-014.)
- The `cloud/modal_runs.run_rung` docstring still lists only the g1t_sf_* methods.
- cem_tune scores 9 x 1000 = 9000 missions in one VecSearch at selection, about 9000 x 6 x 400 arrays. Memory should be fine on this laptop, but batching by finalist would be safer. Use `Outcome.capped_seconds` instead of the 0.5 literal.
- Add to "Descriptive": the re-tuned CEM against the best untuned heuristic R at each rung, and against its own start weights. This is a sanity check that tuning helped.
- `B4_better` runs a second 10,000-resample bootstrap; it is redundant with `i_b` (see 3f).

## Re-checked numbers

- Equivalence 46/46 identical (reported) vs **46/46 identical** (QA re-run at b5aab7f against base 42586b6).
- Suite "only the 6 D-025 goldens fail" (reported) vs **449 collected, 6 failed, same 6 goldens** (QA).
- QA extra: 3/42 B3 x3 outcomes, base vs head, 200 missions x 5 radios x 3 variants: 9/9 identical. `cem_tune.score` with identical weights is deterministic (13.973 s at 6/60 on 128 training missions, scattered).

## Claims assessment

- No EXP-014 result exists yet; no claim to assess.
- "The 3/42 CEM paths are unchanged" -> **supported** (46/46 plus 9/9).
- "The n-drone extension is a faithful generalisation of left/middle/right" -> **not supported as implemented**. It partitions the cells and orders them correctly, but empty sectors create a dead-drone behaviour the original never has (blocker 1).

## Next allowed step

- Fix blockers 1–3. Re-run the equivalence (expect 46/46) and the suite, then return for Gate B attempt 2.
- **Not allowed until Gate B passes:** CEM tuning, B4 pilots or runs on Modal, any EXP-014 evaluation.
- EXP-012 runs at 57799cb are unaffected by this verdict.
