# QA verdict: Gate S2 (EXP-012 infrastructure: map size, size-free networks, fine-tuning) + EXP-012 pre-registration - FAIL

Attempt 2. Reviewer: independent QA (did not write the code). Worktree `feat/scalable-teams`, HEAD d89adb7, clean. Fix commit under review: `git diff 3417251..d89adb7`. Attempt 1: docs/qa/QA-S2-map-size-2026-12-06.md (FAIL). Spec: docs/SCALABLE_TEAMS_PLAN.md "EXP-012 infrastructure: map size (Gate S2)"; D-021 to D-029; experiments/EXP-012-scaled-transfer.md.

**Summary.** Most of attempt 1 is fixed:
- All eight core surviving mutants are now caught (M03, M08, M10, M11, M12, M16, M18, M23).
- `check_exp012_run` closes the label hole I reported.
- The new `exp012_transfer` reproduces the EXP-011 transfer numbers exactly.
- The pre-registration now has explicit H1–H4 rules and records the D-028/D-029 consequence.
- Equivalence is 46/46 again (my own run at d89adb7).
- The suite fails only the 6 D-025 goldens.

Three gaps remain. All are small, but each one is in the provenance chain or in a pre-registered command, which is what attempt 1 asked to close:
1. **Nothing checks that a fine-tune started from the source.** No code ties a fine-tune's `init_sha256` to source seed k's `final.pt`. Attempt-1 blocker 3 asked for this explicitly; it is neither implemented nor mentioned.
2. **The H4 command fails as written** (missing `--policies`).
3. **The new compare check is not tested where it is called.** Removing the call from `load()` passes every test.

## Gate criteria

- [x] **Default map bit-identical (D-025).** `git archive d89adb7` into a scratch directory, then `experiments/s0_equivalence.py --out` there.
  - Against results/s2/equivalence_base_42586b6.json: **46 identical, 0 different**.
  - Against the committed results/s2/equivalence_head.json: **46/46**.
  - The package changes in d89adb7 have no effect on the default path:
    - mappo: the grad-log order, which matters only when `actor_freeze_updates > 0`;
    - env_core: a refusal;
    - rl_eval: a new header key.
- [x] **Full suite at d89adb7 (venv python):** 429 tests, **423 passed, 6 failed, all D-025 goldens**: test_g1 b3bd823, test_g1t a44b784, test_g1t_hard 158a0e3, test_g2 flag-off, test_private_reports ×2. tests/test_map_size.py: 54/54 pass.
- [x] **Arena rules, information rules, size-free networks, fine-tune loading and freezing.**
  - Attempt-1 evidence stands.
  - The new tests kill the gather-channel, normaliser, evaluation-map, particle-count, forecast-clip and prior-clip mutants (table below).
  - The private and hard variants at other sizes are now refused in `VecSearch` too (N09 caught). This removes the untested private path; the plan's Gate S2 checks were reworded to match.
  - Sweep rows are now in the plan table. I checked `range(8, L−3, 5)`: 7/8/9/10 rows.
- [x] **Evaluation records.**
  - `particles_used` is in the rl_eval header and tested (N10 caught: 4180 at 60 m).
  - The warm-up gradient is now logged after the freeze. This is cosmetic and untested (N11 survives).
- [~] **compare: EXP-012 label provenance (attempt-1 blocker 2).** I ran a dry run on fake data built from runs/exp011 (configs, manifests and headers edited; script in my scratchpad).
  - Intended comparisons pass:
    - **H1** (g1t_noid at 61791fc vs g1t_sf at HEAD, `--parent-commit 61791fc…`): OK. Without `--parent-commit` it is refused (different commits).
    - **H4** (g1t_sf zero-shot copies trained at 3/42 and evaluated at 4/48, vs g1t_sf_ft trained at 4/48 with init): OK, but only with `--policies` (blocking 2).
  - Holes from attempt 1 are now refused:
    - ft trained at 5/54 and evaluated at 4/48;
    - a zero-shot copy whose config says 4/48;
    - ft without init;
    - g1t_sf_scratch with init.
  - **Still accepted:** g1t_sf_ft seed 0 with `init_sha256` = S seed 3's hash, or any other non-empty hash (blocking 1).
  - **N03 survives:** replacing the `check_exp012_run(...)` call in `load()` with `pass` passes test_map_size, test_eval_integrity, test_provenance, test_scalable_teams, test_g1t and test_g1t_hard_and_ablation (blocking 3).
- [~] **Pre-registration complete and unambiguous (attempt-1 blocker 3).**
  - Done:
    - H1–H4 each state the metric, the cap per rung, the action rule (sampled decisive), the reference (best of B1/B2/B2r at the rung) and the interval type (H1, H4 two-level; H2, H3 mission-level paired bootstrap of the seed-mean);
    - "4/4 seeds" is defined for each rule. For H4 it is eval.compare's definition: ceil(0.8·4) = 4, each F seed's mean against Z's mean over seeds;
    - the Gate S confound is stated (source-quality gate only);
    - multiplicity: 9 per-rung decisions plus Gate S, uncorrected, stated;
    - the D-012 step counting and the entropy restart are recorded;
    - C and X appear only as "not run" (D-029, D-028). No rule, descriptive item or budget line still depends on them, and the consequence "F − Z cannot be attributed to pre-training" is written into H4.
  - Two gaps:
    - **The H4 command does not run as written** (blocking 2).
    - **The F provenance check promised in attempt-1 blocker 3** ("for F a check that `init_sha256` equals source seed s's done.json hash") **is absent** (blocking 1).
- [x] **exp012_transfer.py and its tests.**
  - It reproduces results/exp011/transfer_{sampled,mode}.md exactly when pointed at the EXP-011 n4 data (see Re-checked numbers).
  - It refuses a wrong map, a done.json mismatch and non-pre-registered seeds.
  - Mutants N04–N08 are caught. N12 (using seed 0 instead of the seed-mean in the bootstrap) survives because the test's seeds are mostly identical (note).
- [x] **Leakage.** No change to the actor or critic inputs in d89adb7; the attempt-1 finding stands.

## Blocking issues (must fix before PASS)

1. **No check ties a fine-tune to its source run.** The H3 and H4 decisions read `n<k>_s<L>/g1t_sf_ft/seed<k>`. Neither `exp012_transfer.load_rung` nor `compare.check_exp012_run` verifies that the run's `init_sha256` equals source seed k's `final_sha256`, so a fine-tune from the wrong seed, or from an unrelated file, passes both. Confirmed in the dry run: compare accepts F seed 0 with S seed 3's hash. `run_rung` builds the path correctly, so this is a provenance gap, not a known error. Attempt 1 required it before the evaluations are read.
   - **Smallest fix**, in `exp012_transfer.load_rung`, for arm F seed s:
     - read `<rung>/g1t_sf_ft/seed<s>/config.json`;
     - require `init_sha256 == json.load(<rung>/g1t_sf/seed<s>/done.json)["final_sha256"]` (the zero-shot copy carries S seed s's done.json);
     - optionally also require the flags to equal `compare.SIZE_FREE_FLAGS` and `budget == 300000`.
   - Add the same equality to compare. In `load()`, when both `g1t_sf/seed<s>` and `g1t_sf_ft/seed<s>` are in the run set, check it against the g1t_sf `done.json` in the root.
   - Add one test with a mismatched hash for each tool.
2. **The pre-registered H4 command fails.** `eval.compare` defaults `--policies` to B1–B3, but B3 is not run at the rungs (modal `scripted` writes B1, B2, B2r only). The dry run gives "missing expected files". With `--policies b1_sweep b2_greedy b2_radio_greedy` it runs. **Fix:** add `--policies b1_sweep b2_greedy b2_radio_greedy` to the H4 command in experiments/EXP-012-scaled-transfer.md. Text only; H1, which uses runs/exp011/scripted with B3, is fine.
3. **The `load()` call of `check_exp012_run` is untested (N03 survives).** `test_compare_checks_the_exp012_run_labels` calls the function directly, so removing its only call site in `load()` reopens the attempt-1 hole silently. **Fix:** one test through `compare.load` (or `compare.main`) on a tmp root. For example, take two labels with minimal config.json, log.jsonl, manifest_train.json and npz headers, and set `g1t_sf_ft/seed0` to be trained at (5, 54) while it is evaluated at (4, 48). Assert `CompareError`. The test for blocker 1 can share the fixture.

## Non-blocking notes

- **M27 still survives.** `check_configs` would exempt RUN_FIELDS for every label. With `check_exp012_run` in place this matters only for non-EXP-012 labels (the training team or map could differ silently), and RL_MATCH still matches the evaluated team and map. A one-line test with two `g1t_noid` configs at drones 3 vs 5 would kill it.
- **M09 and M15 survive.** These are the trunk cell count and the pooled-critic time channel, recommended but not required in attempt 1. M17 (private box in beliefs) survives, but that path is now refused by `VecSearch`.
- **N11 survives.** No test checks that `grad_actor` is 0 during the warm-up. This is cosmetic.
- **N12 survives.** In `test_exp012_transfer_rule_per_rung_and_arm`, Z and F seeds are identical except for one, so bootstrapping seed 0 instead of the seed-mean is not detected. Give the four seeds different values in one arm.
- **H4 wording.** "same seeds; F seed k starts from S seed k" could be read as a seed-paired analysis. eval.compare's two-level bootstrap and seed count do not pair by seed index (EXP-011 used the same convention and said so). Add "(not paired by seed index)" to avoid a post-hoc reading.
- **Plan edit after attempt 1.** The Gate S2 checks were reworded: private at 60 m is replaced by "refused at other sizes". This is acceptable because the variant is now undefined there by code, but the line has no "(changed at QA attempt 1)" tag like the Sweep-rows line.
- **STATUS table.** There is still no Gate S2 row (attempt-1 note). I did not edit docs/STATUS.md: the caller restricted my writes to this file. The implementer should add the row with this verdict.
- **Budget.** About $8.5–9 of about $21.1 now (D-028, D-029). There is still no run before the user agrees, as the record says.

## Mutation testing (scratch `git archive d89adb7`, tests/test_map_size.py; M27, N03, N11 and N12 also against test_eval_integrity, test_provenance, test_scalable_teams, test_g1t and test_g1t_hard_and_ablation minus their goldens)

| id | mutation | attempt 1 | attempt 2 |
|---|---|---|---|
| M03 | gather `POSITION_CHANNEL = 2` | survived | **caught** |
| M08 | value normaliser not loaded on fine-tune | survived | **caught** |
| M09 | trunk rescales with 196 cells | survived | survived (recommended only) |
| M10 | rl_eval does not pass size | survived | **caught** |
| M11 | rl_eval particles not scaled | survived | **caught** |
| M12 | trainer collect uses `cfg.particles` | survived | **caught** |
| M15 | pooled-critic time t/100 | survived | survived (recommended only) |
| M16 | forecast clipped at 42 | survived | **caught** |
| M17 | private report box not scaled in beliefs | survived | survived (path now refused in VecSearch) |
| M18 | prior x0 clip 2..40 at 60 m | survived | **caught** |
| M23 | scripted_eval does not pass size | survived | **caught** |
| M27 | RUN_FIELDS exempted for every label | survived | survived (note) |
| N01 | check_exp012_run: no source-rung check | – | caught |
| N02 | check_exp012_run: no train = evaluated check | – | caught |
| **N03** | check_exp012_run not called from load() | – | **survived (blocking 3)** |
| N04 | transfer rule without the 4/4 seeds condition | – | caught |
| N05 | transfer rule on the mean instead of the upper bound | – | caught |
| N06 | exp012_transfer skips the done.json check | – | caught |
| N07 | best reference = max | – | caught |
| N08 | exp012_transfer ignores the map size | – | caught |
| N09 | VecSearch refusal removed | – | caught |
| N10 | `particles_used` = base count | – | caught |
| N11 | grad logged before the freeze | – | survived (note) |
| N12 | bootstrap uses seed 0 instead of the seed-mean | – | survived (note) |

All eight mutants that attempt 1 made blocking are caught. Of the new-code mutants, 10 of 13 are caught.

## Re-checked numbers

- Equivalence base 42586b6 vs d89adb7, this laptop: reported 46/46; **reproduced 46/46**, and also 46/46 against the committed head file.
- Suite: reported "only the 6 D-025 goldens fail"; **reproduced** (6 failed of 429).
- exp012_transfer on the EXP-011 4-drone data (labels g1t_sf/g1t_sf_ft = copies of g1t_noid at rung 4@42) reproduces results/exp011/transfer_*.md exactly:
  - sampled: 12.15 (0.22), best b2_radio_greedy 19.14, −6.99 [−7.85, −6.17], 4/4;
  - mode: 12.08 (0.12), −7.06 [−7.91, −6.23], 4/4.
  - So the new tool computes EXP-011's statistic.
- eval.compare dry runs (fake EXP-012 trees from runs/exp011): H1 OK; H4 OK only with `--policies`; 4 of 5 mislabelled trees refused, and the wrong-source fine-tune is accepted (blocking 1).

## Claims assessment

- "Default map and earlier paths bit-identical after d89adb7" → **supported** (46/46, suite).
- "A test per surviving mutant; all caught" → **supported** for M03, M08, M10–M12, M16, M18 and M23.
- "compare checks the EXP-012 run labels" → **partly**:
  - the check is correct;
  - its call site is untested (N03);
  - it does not tie a fine-tune to its source.
- "EXP-012 rules rewritten (H1–H4, interval types, commands, multiple comparisons)" → **supported except** the H4 command (fails as written) and the missing F-source check promised in attempt 1.
- EXP-012 results: none; no claims to assess.

## Next allowed step

- **No EXP-012 run yet** (S, Z or F). The implementer fixes blockers 1–3: one check in exp012_transfer plus a matching check in compare, one flag in the H4 command, and two or three tests. These do not touch `sim/`, `belief/`, `algos/` or the networks, so no equivalence re-run is needed unless package code outside `eval/` and `experiments/` changes. Then re-run the suite and request Gate S2 QA attempt 3 (the last of 3).
- After PASS, the user must agree the about $8.5–9 run plan before launch.
