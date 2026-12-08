# QA verdict: Gate B (EXP-014 baselines at the EXP-012 rungs) + EXP-014 pre-registration - PASS WITH NOTES

Attempt 2. Reviewer: independent QA (did not write the code). Worktree `feat/scalable-teams`, HEAD be4fdad. The fix commit is e630d21. be4fdad changes only EXP-012 results and its record; no code. Reviewed `git diff b5aab7f..e630d21` against attempt 1 (docs/qa/QA-B-rung-baselines-2026-12-06.md).

Nothing was run on Modal. runs/ was not touched. Mutation work was done on a scratch export (`git archive e630d21`). The worktree is clean after the review.

The caller instructed that this report is the only file I may write, so docs/STATUS.md is not updated here. Its QA column for Gate B should read: "PASS WITH NOTES, attempt 2 (docs/qa/QA-B-rung-baselines-2026-12-06-r2.md; earlier FAIL: docs/qa/QA-B-rung-baselines-2026-12-06.md)".

**Summary.**
- **Blocker 1 is fixed.** No sector is empty at any rung or width, and no drone is parked at the corner. The 3/42 paths are unchanged (46/46).
- **Blocker 3 is fixed.**
- **Blocker 2 is mostly fixed.** 41 of 50 QA mutants are caught. The 9 survivors are:
  - 4 are gaps in the "baseline better" rules;
  - 3 are keys of the full B4 config check that no test exercises;
  - 1 is the wiring of `check_label_settings` into `compare.load`;
  - 1 was a weak mutant of mine; a stronger version of M09 is caught.

  I checked the uncovered rules directly against the current code, and they behave as pre-registered. These rules are used only in the final EXP-014 analysis, not in CEM tuning or B4 training. So the missing tests are a condition on the analysis step, not on the next steps.

## Gate criteria

- [x] **Full suite (venv python, HEAD be4fdad).** 471 collected. **6 failed, exactly the D-025 goldens:**
  - test_g1 b3bd823;
  - test_g1t a44b784;
  - test_g1t_hard 158a0e3;
  - test_g2 flag-off;
  - test_private_reports x2.

  Everything else passes, including tests/test_rung_baselines.py (22 test functions, parametrised).
- [x] **3/42 paths unchanged.** QA re-ran `experiments/s0_equivalence.py` at HEAD (code identical to e630d21): **46 identical, 0 different** vs `results/s2/equivalence_base_42586b6.json`. The stored `results/exp014/equivalence_head_gate_b.json` is also 46/46 vs base. Note: that file dates from b5aab7f and was not regenerated after the fix; the QA re-run covers e630d21.
  - In the code, `sectors` still takes the original left/middle/right expression when `d == DRONES`. `band_bounds` is reached only for n ≠ 3.
  - `test_general_sectors_reduce_to_left_middle_right_for_three_drones` checks that `band_bounds(n=3, 42)` reproduces the original partition.
- [x] **Blocker 1 (empty sectors) fixed.**
  - **QA re-measurement** on 1000 validation missions: the share of missions with an empty sector, using the real report positions and `band_bounds`.

    | rung | w = 2.5 | w = 4.09 (start) | w = 6 | w = 8 |
    |---|---|---|---|---|
    | 3/42 (original rule) | 0 | 0 | 0 | 0 |
    | 4/48 | 0 | 0 | 0 | 0 |
    | 5/54 | 0 | 0 | 0 | 0 |
    | 6/60 | 0 (was 0) | **0 (was 0.16)** | **0 (was 0.68)** | **0 (was 1.00)** |

  - **How often the shift is active** (share of missions): 4/48: 0 / 0 / 0.23 / 0.55. 5/54: 0 / 0.10 / 0.52 / 1.00. 6/60: 0 / 0.26 / 0.79 / 1.00.
  - **Equal-width fallback:** used only at 6/60 with w = 8 (2w(n−2) = 64 > 54).
  - **Behavioural check** (QA wrapper recording each drone's goal, 200 validation missions, reliable radio): no mission has a drone whose goal stays at cell 0 (1.5, 1.5) throughout. Capped time:

    | rung | w = 4.09 | w = 8 |
    |---|---|---|
    | 6/60 | 14.99 s | 15.98 s |
    | 4/48 | 13.87 s | 19.73 s |

  - **Rule checked by hand:**
    - b_0 ≥ 3, so band 0 always holds the 1.5 m column.
    - b_last ≤ L − 3, so the last band holds the L − 1.5 column.
    - Inner bands are half-open intervals of length 2w ≥ 5 m > 3 m, so they hold at least one cell centre.
    - The fallback spacing L/n ≥ 10 m.

    So the defensive "empty → any cell" branch cannot be reached. It is tested by monkeypatching (and M38/M39 are caught).
  - **Faithfulness: reasonable.** The extension keeps the left-to-right order, the inner widths 2w, and report-centring whenever the set fits. It translates the set only when it would leave the map, which is the smallest change that keeps every drone in a non-empty sector. The rule is stated in the EXP-014 record and fixed before any tuning.
- [~] **Blocker 2 (tests that can fail).** 41/50 mutants caught; table below. All of attempt 1's named survivors are now caught except M18 (and M11, whose check was replaced by the full-config check; see notes). Surviving rules were verified directly (Re-checked numbers).
- [x] **New checks present and correct.**
  - `load_b4` compares every key of `b4_expected_config(n, L)` (`config_dict(load_config("configs/b4_sf.yaml", drones, size))` without seed and device) and requires `seed == s`. This matches how `algos.train` writes config.json (`load_config(..., seed, budget, device, missions, drones, size, **init)` → `config_dict`). Modal `run_rung` passes only seed, device, drones and size for b4_sf, so a correct run passes the check and a run with `init_from` or another changed field is refused.
  - B4-better is now exactly `i_b.low > 0 and agree_b >= ceil(0.8 kb)`. That mirrors the F rule and matches the record.
  - `compare.check_label_settings` is factored out and tested.
  - `require_supported_map` refuses any non-standard task; M27 and M27b are caught.
- [x] **Blocker 3 (pre-registration).** experiments/EXP-014-rung-baselines.md now has:
  - (e) the timing statement. It discloses that the user had seen F's capped times at 48/54 m and a local B1/B2/B2r preview. None of the EXP-014 baselines existed. The rules are mechanical, so this is acceptable as disclosed.
  - (c) the sector rule, including fallbacks.
  - (f) the exact B4-better rule.
  - (a) the fixed-budget / unconverged-B4 caveat (EXP-005, +2.6 s at 5e6).
  - (b) survival-weighted vs actual steps (D-012).
  - (d) the 2-seed caveat.
  - the descriptive check that tuning helped.
- [x] **Notes from attempt 1.**
  - `cem_tune` now scores finalists one by one and uses `out.capped_seconds`. M42 (steps instead of seconds) is caught.
  - The `run_rung` docstring lists b4_sf.
  - The `require_supported_map` docstring now matches the code.
- [x] **Research hygiene.**
  - Still before any CEM tuning, B4 training or EXP-014 evaluation: there are no `baselines/weights/lookahead-n*` files, and results/exp014 holds only the equivalence file.
  - D-030 is recorded.
  - No claim is made.

### Mutation results (scratch copy of e630d21; tests/test_rung_baselines.py first, then test_map_size, test_baselines, test_scalable_teams, test_eval_integrity, test_equivalence, test_eval)

| id | mutant | result |
|---|---|---|
| M01 | band offset (n−1)/2 | caught |
| M02 | spacing w instead of 2w | caught |
| M03 | band order reversed | caught |
| M04 / M05 | generations / selection on validation ids | caught / caught |
| M06 | elite sort flipped | caught |
| M07 | finalist argmax | caught |
| M08 | no 0.55 spread floor | caught |
| M09 | no common random numbers (QA's first version only rolled the tiled ids: same mission set, so a weak mutant, survived) | **caught** with per-candidate missions |
| M10 | cohort[0] = mean removed | caught |
| M11 | full B4 check skips `flags` | **SURVIVED** |
| M11b–e | skips gamma / init_from / actor_freeze_updates / budget | caught |
| M11f | skips drones and size | **SURVIVED** |
| M11g | skips method | **SURVIVED** |
| M12 / M12b | whole B4 config check / config seed check removed | caught / caught |
| M13 | CEM rung-weights check removed | caught |
| M14 | F_better direction flipped | caught |
| M15 | B4_better always False | caught |
| M16 | B4_better uses F's seed count | caught |
| M16b | B4_better `i_b.high > 0` instead of `low > 0` | **SURVIVED** |
| M16c | B4_better without the seed rule | **SURVIVED** |
| M16d | B4_better with 50% of seeds | **SURVIVED** |
| M17 | F-vs-CEM all → any | caught |
| M18 | CEM-better all → any | **SURVIVED** |
| M19 | same-missions check removed | caught |
| M20 | B4 checkpoint vs done.json removed | caught |
| M21 / M21b | B4 header rung/full split / actions-seed check removed | caught / caught |
| M22 | CEM header check removed | caught |
| M23 | F-vs-CEM on seed 0 | caught |
| M25 | weight path ignores size | caught |
| M26 | 42 m cell_index on extended path | caught |
| M27 / M27b | require_supported_map no-op / old rule | caught / caught |
| M28 / M29 | Transit setup every call / original refusal skipped | caught / caught |
| M30 | compare b4_sf gamma setting removed | caught |
| M30b | `check_label_settings` not called in `compare.load` | **SURVIVED** |
| M31 | b4_sf.yaml gamma 1.0 | caught |
| M32 | compare accepts init on b4_sf | caught |
| M33 | band shift removed | caught |
| M34 | right-edge shift dropped | caught |
| M35 | margin 0 instead of 3 m | caught |
| M36 | too-wide fallback removed | caught |
| M37 | equal-width bounds L·k/n off by one | caught |
| M38 | empty-sector fallback removed | caught |
| M39 | fallback gives every drone all cells | caught |
| M42 | tuner scores steps, not seconds | caught |

## Blocking issues (must fix before PASS)
None for Gate B.

**Condition before the EXP-014 analysis (running `experiments.exp014_baselines` on real results):** add tests for the surviving decision-rule and input-check mutants (note 1). This does not block CEM tuning, B4 pilots, B4 runs or the CEM validation evaluation.

## Non-blocking notes

1. **Tests to add before the EXP-014 analysis** (smallest fix; each is a few lines with the existing `_layout` helper):
   - **M16b/c/d:**
     - Δ interval above 0 but only 3 of 4 B4 seeds below F's mean → `B4_better` False.
     - Interval straddling 0 with 4/4 B4 seeds below → False.
     - 2 B4 seeds, only 1 agreeing → False.
     - 2 agreeing → True.
   - **M18:** F-vs-CEM interval above 0 with one F seed below CEM's mean → `CEM_better` False. (QA's case B below; attempt 1 already asked for this mirror case.)
   - **M11/M11f/M11g:** add `flags` (for example `reward.expected_detection: true`), `drones` (trained at another rung) and `method` to the `test_exp014_input_checks` breakages. The flag case was named in attempt 1, and the flag set is what makes the run B4.
   - **M30b:** one `compare.load` test with a b4_sf config.json at gamma 1.0 (end to end, not only the helper).
2. **"Tuning helped" is only partly in the code.** The record says the validation table reports the re-tuned CEM next to the best untuned heuristic at each rung. `exp014_baselines.summarise` discards the scripted references (`learned, _ = load_rung(...)`) and the table has no heuristic column. Either add the best of B1/B2/B2r per rung to the table, or state in the results that the comparison comes from results/exp012/descriptive_by_rung.md. The start-vs-chosen comparison on the same 1000 training missions is in the tuner log (finalist 0 = start).
3. **The sector width becomes inert near the upper bound.** At 6/60 with w > 6.75 m (2w·4 > 54), the boundaries fall back to fixed equal-width sectors, independent of the report and of w. At large w the shift is active in most missions (6/60: 79% at w = 6, 100% at w = 8). This is a defined, pre-registered rule, but the search surface has a plateau there. In the EXP-014 results, report the chosen w per rung and the share of validation missions with shift or fallback active.
4. **3 drones at sizes other than 42 m use the original left/middle/right rule** (`d == DRONES`), not `band_bounds`. The record says "n = 3 at 42 m". This does not matter for EXP-014's rungs (4/48, 5/54, 6/60). If a 3/L rung is ever added, either document this or route n = 3, L ≠ 42 through `band_bounds`.
5. `results/exp014/equivalence_head_gate_b.json` was produced at b5aab7f. A same-machine re-run at e630d21 (QA's, 46/46) could be committed next to it for provenance.

## Re-checked numbers
- **Equivalence:** reported 46/46. **QA re-run at HEAD: 46 identical, 0 different** vs base 42586b6. The stored head file is also 46/46.
- **Suite:** reported "only the 6 D-025 goldens fail". **QA: 471 collected, 6 failed, the same 6 goldens.**
- **Empty sectors at 6/60** (w = 4.09 / 6 / 8): attempt 1 measured 0.16 / 0.68 / 1.00. **Now 0 / 0 / 0.** 4/48 and 5/54 are also 0 at all widths.
- **Direct rule checks** (QA script, `_layout` fixture, current code, 2000 resamples):
  - A: Δ interval [+0.85, +4.0], 3/4 B4 seeds → `B4_better` False ✓.
  - B: CEM interval [+2.13, +2.13], one F seed below CEM → `CEM_better` False ✓.
  - C: interval [−4.99, +5.01], 4/4 B4 seeds → False ✓.
  - D: 2 B4 seeds, 1 agreeing → False ✓.
  - E: 2 B4 seeds, both agreeing, interval [+3.0, +4.0] → True ✓.

## Claims assessment
- No EXP-014 result exists; no claim to assess.
- "The 3/42 CEM paths are unchanged" → **supported** (46/46, QA re-run).
- "The n-drone extension never leaves a sector empty" → **supported**: argued by hand from the rule, measured at 0 on 1000 missions at all rungs and widths, and seen in behaviour (no drone parked at the corner).
- "The extension is a faithful generalisation of left/middle/right" → **supported, with a disclosed deviation**. The sectors are report-centred when they fit and translated when they would leave the map. Above w = (L − 6)/(2(n − 2)) they become fixed equal-width sectors (note 3).

## Next allowed step
- Gate B is closed (PASS WITH NOTES). The implementation agent may start, in the record's order:
  1. B4 Modal pilots for cost (seed 900, 10 updates per rung);
  2. the user's decision on the number of B4 seeds;
  3. local CEM tuning at 4/48, 5/54 and 6/60;
  4. B4 runs at one commit, then the CEM validation evaluation.
- Before running `experiments.exp014_baselines` on real results, add the tests in note 1 and resolve note 2.
