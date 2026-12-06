# QA verdict: Gate S2 (EXP-012 infrastructure: map size, size-free networks, fine-tuning) + EXP-012 pre-registration - PASS WITH NOTES

Attempt 3 (the last of 3 allowed). Reviewer: independent QA (did not write the code). Worktree `feat/scalable-teams`, HEAD 4f15959, clean. Fix commit under review: `git diff d89adb7..4f15959`. Earlier verdicts: docs/qa/QA-S2-map-size-2026-12-06.md (attempt 1, FAIL), docs/qa/QA-S2-map-size-2026-12-06-r2.md (attempt 2, FAIL). Spec: docs/SCALABLE_TEAMS_PLAN.md "EXP-012 infrastructure: map size (Gate S2)"; D-021 to D-029; experiments/EXP-012-scaled-transfer.md.

**Summary.** All three attempt-2 blockers are fixed and tested:
1. A fine-tune is now tied to its source seed, in both tools.
2. The H4 command runs as written.
3. compare's EXP-012 check is tested where it is called.

The two notes I re-tested are also fixed (M27, N11). Every mutant from attempts 1 and 2 that was required is caught, plus 6 new mutants of the new checks. Only N12 survives; it is a note. No simulation, belief, network or trainer code changed since d89adb7, where I verified equivalence at 46/46 in attempt 2. The suite fails only the 6 D-025 goldens.

## Gate criteria

- [x] **No package code changed since the equivalence check.** `git diff --stat d89adb7..4f15959` lists only:
  - docs/SCALABLE_TEAMS_PLAN.md, docs/STATUS.md, docs/qa/…-r2.md;
  - eval/compare.py (+19);
  - experiments/EXP-012-scaled-transfer.md, experiments/exp012_transfer.py;
  - tests/test_map_size.py.

  `git diff --stat d89adb7..4f15959 -- sim belief algos cloud baselines configs` is empty. eval/compare.py is analysis-only. My attempt-2 equivalence result (46/46 identical against base 42586b6) therefore still holds, and no re-run is needed.
- [x] **Full suite at 4f15959 (venv python).** 432 collected (429 + 3 new). **6 failed, all D-025 goldens:**
  - test_g1 b3bd823;
  - test_g1t a44b784;
  - test_g1t_hard 158a0e3;
  - test_g2 flag-off;
  - test_private_reports ×2.

  tests/test_map_size.py: **57 passed**, run separately (125.9 s).
- [x] **Blocker 1 (fine-tune tied to its source seed).**
  - **compare.** `compare.check_finetune_sources` is called from `load()` after `check_configs`. When both `g1t_sf` and `g1t_sf_ft` are compared, it requires `g1t_sf_ft/seed<k>/config.json["init_sha256"]` to equal `g1t_sf/seed<k>/done.json["final_sha256"]`, and it refuses a missing source done.json.
  - **exp012_transfer.** `load_rung` checks the same equality for arm F against the Z directory's done.json, and Z's done.json is already checked against Z's evaluated `checkpoint_sha256`.
  - **The chain is sound.** I checked `cloud/modal_runs.eval_transfer` (lines 205–206): it copies done.json together with final.pt into the zero-shot directory. `run_rung` (lines 252–254) fine-tunes from `<exp>/g1t_sf_seed<s>/g1t_sf/seed<s>/final.pt`. So the rung's Z done.json is the source seed's done.json.
  - **Tests.** `test_exp012_transfer_refuses_a_fine_tune_from_another_source_seed` and `test_compare_load_accepts_the_h4_layout_and_refuses_mislabelled_runs` (seed k from source k+1). Both kill their mutants (table below).
  - **Dry run.** Refused in both tools: F seed k started from source seed k+1, F from an unrelated hash, and a missing source done.json.
- [x] **Blocker 2 (H4 command).**
  - experiments/EXP-012-scaled-transfer.md H4 now passes `--policies b1_sweep b2_greedy b2_radio_greedy` and adds "(B3 does not exist at the rungs)".
  - It now says "the two-level bootstrap resamples seeds of each arm independently, not paired by seed index".
  - It records that both tools check the source hash.
  - Dry run: the command as written exits 0. Without `--policies` it fails with "missing expected files … b3_lookahead / b3_miss_likelihood", which confirms the flag is needed.
- [x] **Blocker 3 (N03).** The new end-to-end test builds complete fake run directories and calls `compare.load`:
  - it accepts the H4 layout;
  - it refuses: F trained at 5/54 and evaluated at 4/48, F from the wrong seed, and F without init.

  N03 (`check_exp012_run` call in `load()` replaced by `pass`) is now **caught**.
- [x] **Notes addressed.**
  - **M27:** `test_run_field_exemption_is_only_for_exp012_labels` (g1t vs g1t_noid at size 42/48 and drones 3/5 are refused). M27 is caught.
  - **N11:** the warm-up test asserts `(stats["grad_actor"] == 0) == (update < 2)`. N11 is caught.
  - **Plan tag:** the Gate S2 checks line now starts "(Reworded at Gate S2 QA attempt 1.)".
  - **STATUS:** the Gate S2 row was added, with QA "attempt 1 FAIL, attempt 2 FAIL; attempt 3 pending".
- [x] **Earlier gate criteria** (arena rules, information rules, size-free networks, fine-tune loading and freezing, evaluation records, leakage). No package code changed, so the attempt-1 and attempt-2 evidence stands. The at-risk mutants re-run below are all still caught.
- [x] **Pre-registration complete and unambiguous.**
  - H1–H4 rules, interval types, commands, multiplicity, the D-028/D-029 consequences and the source-quality-only reading of Gate S are as in attempt 2.
  - The H4 command now runs.
  - The F provenance check promised in attempt 1 now exists.
  - No rule depends on runs that will not happen (C, X).

## Blocking issues (must fix before PASS)

None.

## Non-blocking notes

1. **N12 still survives.** Bootstrapping seed 0 instead of the seed-mean in `exp012_transfer.summarise` passes the tests, because in `test_exp012_transfer_rule_per_rung_and_arm` the seeds of each arm are nearly identical. The code is correct (I read it, and it reproduces EXP-011's table exactly). Give the four seeds of one arm different values so the interval would move. Recommended before the H2/H3 tables are produced; not required.
2. **Z is not tied to the Gate S source run by any tool.** exp012_transfer and compare check F against the rung's Z copy, and Z's checkpoint against Z's done.json. Nothing checks that the rung's Z done.json equals the Gate S run's done.json (`<exp>/g1t_sf_seed<k>/g1t_sf/seed<k>/done.json`). `eval_transfer` copies the file correctly, so this is a remaining provenance link, not a known error. A wrong copy would also move F consistently, because F is checked against the same file. Optional: one equality check in `load_rung` when the source tree is present locally.
3. **exp012_transfer does not check F's config** (flags = `compare.SIZE_FREE_FLAGS`, `budget` 300000, `actor_freeze_updates` 5). compare does this for H4 through LABEL_FLAGS and LABEL_SETTINGS, but H3 reads only exp012_transfer. Optional.
4. **`check_finetune_sources` runs only when both labels are in one comparison.** This is enough for H4, the only pre-registered compare call with g1t_sf_ft. H3 is covered by exp012_transfer.
5. **M09, M15, M17** remain survivors from attempt 1 (recommended only; M17's path is refused in VecSearch). They are unchanged.
6. **STATUS QA column.** I did not edit docs/STATUS.md: the caller restricted my writes to this file. The implementer should set the Gate S2 row's QA cell to "PASS WITH NOTES, attempt 3 (docs/qa/QA-S2-map-size-2026-12-06-r3.md; earlier FAIL: …, …-r2.md)".
7. **Budget and consent.** About $8.5–9 of about $21.1 (D-028, D-029). There is still no EXP-012 launch before the user agrees, as the record states.

## Mutation testing (scratch `git archive 4f15959`)

- Broad set: test_map_size, test_eval_integrity, test_provenance, test_scalable_teams, test_g1t, test_g1t_hard_and_ablation. Baseline failures (the two goldens) were subtracted.
- Narrow set: test_map_size.

| id | mutation | tests | result |
|---|---|---|---|
| N03 | `check_exp012_run` call in `load()` → `pass` | broad | **caught** (was survived) |
| N13 | `check_finetune_sources` call removed from `load()` | broad | caught |
| N14 | compare: accept any non-empty `init_sha256` | broad | caught |
| N15 | compare: source hash read from the fine-tune's own done.json | broad | caught |
| N19 | `check_finetune_sources` always returns early | broad | caught |
| N16 | exp012_transfer: F source check skipped | narrow | caught |
| N17 | exp012_transfer: source hash of the last seed for every seed | narrow | caught |
| N18 | exp012_transfer: accept any non-empty `init_sha256` | narrow | caught |
| M27 | RUN_FIELDS exempted for every label | broad | **caught** (was survived) |
| N11 | `grad_actor` logged before the freeze | broad | **caught** (was survived) |
| N12 | bootstrap uses seed 0 instead of the seed-mean | narrow | survived (note 1) |
| N01, N02, N20 | check_exp012_run: no source-rung / train = evaluated / init-only-for-ft check | narrow | caught |
| N04–N08 | transfer rule without 4/4; on the mean; no done.json check; best = max; size ignored | narrow | caught |
| M03, M08, M10, M11, M12, M16, M18, M23 | attempt-1 blocking mutants | narrow | all caught |

27 mutants: 26 caught, 1 survived (N12, note).

## Re-checked numbers

- **Suite.** Reported: "only the 6 D-025 goldens fail". **Reproduced:** 6 failed of 432, the same six.
- **H4 dry run.** Fake rung built from runs/exp011/n4 (g1t_sf = copies of g1t_noid with the size-free flags; g1t_sf_ft = copies with fresh checkpoint hashes, `init_sha256` = source seed k, trained at the rung):
  - the pre-registered command exits 0 (difference 0.000 [−0.372, +0.361], no gain claim, as expected for identical data);
  - without `--policies` it is refused;
  - mislabelled trees are refused: wrong source seed, unrelated hash, no init, F trained at 5/54, source done.json missing.
- **Gate S (H1) dry run.** g1t_noid (runs/exp011, 61791fc) vs g1t_sf (copies with the size-free flags, a newer commit in the manifests and headers):
  - with `--parent-commit 61791fc…`: OK;
  - without it: refused (different commits).
- **exp012_transfer.** On the same fake rung it gives Z = 12.15 (0.22) s, best b2_radio_greedy 19.14, −6.99 [−7.85, −6.17], 4/4, transfers. This equals results/exp011/transfer_sampled.md row 4 exactly. Mislabelled F trees are refused.
- **Equivalence.** Not re-run (no package code changed since d89adb7); the attempt-2 result was 46/46.

## Claims assessment

- "Fine-tune tied to its source seed in compare and exp012_transfer" → **supported** (code, tests, dry run, mutants N13–N19 caught).
- "H4 command corrected" → **supported** (runs as written; wording no longer suggests seed pairing).
- "compare's EXP-012 check tested end to end" → **supported** (N03 caught).
- "Only eval/, experiments/, tests and docs changed (no equivalence re-run needed)" → **supported** (`git diff --stat`).
- EXP-012 results: none yet, so no claims to assess.

## Next allowed step

- **Gate S2 passes.** The implementer may update the Gate S2 row in docs/STATUS.md and present the EXP-012 run plan (S, Z, F; about $8.5–9) to the user.
- **No EXP-012 launch before the user agrees.** Optionally, address note 1 (N12 test) and notes 2–3 before reading H2/H3. Any change to package code outside eval/ and experiments/ would need a fresh equivalence check.
