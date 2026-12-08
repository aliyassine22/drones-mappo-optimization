# QA verdict: Gate T (EXP-015 pre-registration + code, before any test-split evaluation) - FAIL

Reviewer: independent QA, attempt 1, 2026-12-07. Commit under review: f4128f9 (parent c4f46ae), branch feat/scalable-teams.
No test-split evaluation was run against real runs or the repository ledger. `results/eval_ledger.jsonl` has the same md5 before and after this review, and no ledger anywhere in the repository has a `test_fast` or `test_bullet` line. All code paths were exercised on copies in the scratch directory, on synthetic fixtures, or with a temporary ledger.

## Gate criteria
Gate T (D-032, EXP-015 "Order of work" step 2): the record and its code are correct and consistent, and the pre-registration is complete and can be run, before any test use.

- [x] **Ledger keeps "once per frozen method" (guide 9.1).** `method_key` = hash|actions|difficulty|n<drones>|s<size>. rl_eval and scripted_eval both use it. A repeat of the same key on a test split is refused (tests/test_exp015.py; mutants M01-M06 and M28 caught). Fields left out of the key (batch, device) make the key coarser, so a CPU/GPU or batch-size repeat is still refused. `--env-variant` reaches the key through `settings["difficulty"]`. For B1/B2/B2r the key differs by rung through n/s. For the CEM it also differs through the rung's weights file in `policy_key`. In EXP-015 runs, `checkpoint.pt` and `final.pt` have the same sha256 (checked at n4_s48 F seed0), so `--checkpoint` cannot be used to get a second key for them. I found no way to evaluate the same deployed method twice without the flag.
- [x] **HR1/HR2 code matches the record.** I checked the definitions, the per-seed rules, the mission-level paired bootstrap (10,000 resamples, seed 0), Bonferroni 1 - 0.05/6 = 99.17%, seeds fixed to 0-3 with no CLI override, and the exploratory banner whenever split != test_fast.
- [x] **Validation outputs unchanged.** I re-ran exp012_transfer and exp014_baselines (sampled and mode, md and json) and exp015_radio on validation. All 10 files are byte-identical to the committed results/exp012, results/exp014 and results/exp015 files.
- [x] **The `--split` checks reject files from another split.** load_rung, load_b4 and load_cem check `header["split"]`. Mutants M08, M09, M24, M25, M29 and M30 were caught. M07 survived for a weak reason (note 1).
- [x] **Suite.** I ran the full suite. 9 failures: the 6 machine-specific D-025 goldens, plus 3 tests in tests/test_eval_integrity.py that failed only because my run set `DRONE_EVAL_LEDGER`. Re-run without it, test_eval_integrity + test_exp015 give 49 passed. A clean copy of HEAD passes test_exp015, test_eval_integrity, test_rung_baselines and test_map_size.
- [x] **Equivalence.** results/exp015/equivalence_head_gate_t.json vs results/s2/equivalence_base_42586b6.json: 46/46 fingerprints identical. I compared the files but did not re-run the equivalence. The change touches only eval/ledger keys and analysis scripts, and the byte-identical validation outputs cover the analysis path.
- [ ] **The pre-registered commands can be run.** The H4 command fails (blocking 1).
- [ ] **Mutation testing of the new decision rules.** 2 decision-changing mutants survived (blocking 2).
- [ ] **The pre-registration is internally consistent.** The rule for re-running interrupted evaluations contradicts the ledger and the "flag not used" rule (blocking 3).
- [x] **Confirmation definition and handling of test/validation disagreement are well defined.** A decision is confirmed if the same decision follows on test. If they disagree, the test result is the result. Nothing is re-tuned afterwards. The H2/H3 reference is re-chosen on test_fast, and the record says so.
- [x] **Scope and omissions are honest.** Gate S, EXP-011 and the original project methods are excluded and keep their unused test splits. 21 decisions, no correction, stated. The Gate S caveat is carried. HR2's limits are stated.

## Blocking issues (must fix before PASS)
1. **The pre-registered H4 command (`eval.compare ... --split test_fast`) cannot run.** `compare.load` calls `check_commits`, which requires every training manifest and every evaluation to share one git commit. The EXP-012 runs (S/Z/F training and validation evaluations, and the scripted references) are all at 57799cb. The record puts the test evaluations "all at the Gate T commit". I reproduced this on a synthetic fixture: a copy of runs/exp012/n4_s48 without .pt files, with the validation npz files relabelled `test_fast`, and the pre-registered H4 command run against it. With the evaluation commit set to f4128f9a, compare refuses with "runs and evaluations were produced by different git commits: 57799cb...: g1t_sf/seed0, ... f4128f9a: g1t_sf/seed0, ...". With the commit set to 57799cb, the same command runs. `--parent-commit` does not help: it only exempts the baseline and scripted labels, and it needs a golden fingerprint. Without a fix, H4 (3 of the 21 decisions) would be decided by a procedure chosen after test data exist.
   *Smallest fix (choose one, before any test evaluation):*
   - (a) Add an opt-in `compare --eval-commit <sha>`. It allows all evaluation manifests (learned and scripted) to come from that one commit, while all training manifests must still share one commit. Justify it with the Gate T equivalence (46/46) and the byte-identical validation re-run. Add a test that refuses a second evaluation commit and a mixed training commit. Put the flag in the H4 commands (sampled and mode).
   - (b) Compute H4 in an EXP-015 script that calls `eval.bootstrap.two_level_difference` exactly as compare does. Add a test that it reproduces results/exp012/ft_vs_zero_*_sampled/summary.json on validation, and change the record's H4 commands.
   Either way, dry-run the corrected H4 command on a synthetic test_fast fixture like the one above.
2. **Two surviving mutants would flip pre-registered decisions** (run in a scratch copy of HEAD against tests/test_exp015.py, test_eval_integrity.py, test_rung_baselines.py and test_map_size.py):
   - M11: `"F_faster": bool(i1.high < 0)`, i.e. the HR1 all-4-seeds rule removed for "F faster". It survived. No test has an off interval below 0 with one F seed not below CEM.
   - M13: `"reverse": bool(i2.high < 0)`, i.e. the HR2 all-4-seeds rule removed for "reverse". It survived, for the same reason.
   - Also cheap to close because they are pre-registered parameters: M20 (`summarise` default resamples 10,000 changed to 1,000) and M21 (bootstrap seed 0 changed to 1) survived. Either could move a borderline interval.
   *Fix:* add the mirror cases of `test_hr1_needs_every_seed_and_hr2_reverse`: the interval is below 0 with 3 of 4 seeds below, and the result is neither F faster nor reverse. Add a test that `main()` uses 10,000 resamples and bootstrap seed 0, for example by monkeypatching `paired_difference` and recording its arguments. Re-insert M11, M13, M20 and M21 and show that each is caught.
3. **The pre-registration contradicts itself on interrupted evaluations.** It says "A failed or interrupted evaluation is re-run only if it wrote no output file. The ledger records both attempts". It also says "`--i-know-this-reuses-test` is not used in EXP-015". But `ledger.begin` writes the `start` line before evaluating, so after an interruption the re-run is refused unless that flag is passed.
   *Fix:* one sentence in the record before it becomes final, for example: "the re-run of an interrupted evaluation that wrote no output uses `--i-know-this-reuses-test` (recorded as `reuses_test`); this is the only allowed use of the flag, and each use is listed in the record."

## Non-blocking notes
1. **The split-check test passes for the wrong reason (M07 survived).** `test_split_checks_refuse_a_file_from_another_split` uses `match="split"`, but pytest's tmp_path contains "test_split_checks..." and the error message includes the path. With the exp012 split check removed, the file is still refused, but only by "other missions or radios" (confirmed in a temp dir whose name does not contain "split"). Match the specific message instead, e.g. `match="not the full test_fast split"`.
2. **The split checks trust `header["split"]` only.** In my fixture, validation files whose header was relabelled `test_fast` (1000 validation ids, `full_split` true) were accepted by all three analyses. rl_eval/scripted_eval cannot produce such files, because `id_header` validates the ids. Still, also checking `ids` against `SPLITS[split]` and `missions == high - low` would make the checks self-contained.
3. **Survivors with no decision effect:** M16/M17 (Bonferroni level; the intervals are descriptive only), M26 (`>=` in the reported seed count; the decision uses `>`), M27 (the off/radio check in `radio_split`; a missing `off` would raise later anyway). Optional tests.
4. **The ledger is one per checkout.** The once-per-method guarantee holds only if every EXP-015 test evaluation runs in this worktree with `DRONE_EVAL_LEDGER` unset, and the ledger is committed afterwards. Modal and queue runs use per-run ledgers. State this in the record's Evaluation section.
5. **Keys written before Gate T** were bare hashes and would not match new keys. No test line exists in any ledger (all 70+ ledger files checked), so nothing is exposed now. Optionally, have `check` also treat a prior bare-hash key with the same split as a use.
6. **Spec interpretation.** "Frozen method = checkpoint/policy + deployment (actions, variant, team, map)" is an interpretation of guide 9.1. It is reasonable and matches D-032's list, but it should get its own line in DECISIONS.md or a note in the guide.
7. **Test isolation.** `ledger._path` lets `DRONE_EVAL_LEDGER` override a monkeypatched `ledger.LEDGER`, so 3 tests in test_eval_integrity fail whenever that variable is set. This predates Gate T. A fixture that clears the variable would fix it.

## Re-checked numbers
- Exploratory validation radio table (record): HR1 +0.12 [-0.61, +0.85] / +0.73 [+0.10, +1.35] / +1.02 [+0.40, +1.64]; HR2 +1.21 [+0.55, +1.86] / +1.46 [+0.92, +1.99] / +1.41 [+0.90, +1.91], 4/4 seeds.
  - The repository script reproduces these byte-identically.
  - My own independent script (raw npz, own bootstrap with seed 12345): HR1 +0.12 [-0.60, +0.86] / +0.73 [+0.12, +1.37] / +1.02 [+0.41, +1.66]; HR2 +1.21 [+0.55, +1.85] / +1.46 [+0.93, +2.01] / +1.41 [+0.90, +1.92]. Seed D all > 0 at every rung. F seeds above CEM off: 2, 4, 4. These agree within bootstrap noise.
- EXP-012 transfer and EXP-014 baselines tables (sampled and mode): byte-identical after re-running with the new `--split` code (default validation).
- Equivalence: 46/46 identical (file comparison).

## Claims assessment
- No results claims are made at Gate T. The exploratory validation radio results are correctly labelled as already seen and not a test of B.
- "Validation outputs byte-identical": supported.
- "Ledger is once per frozen method": supported, with notes 4-5.
- "Pre-registered commands produce the decisions": not supported for H4 (blocking 1).

## Next allowed step
- No test-split evaluation may start. Fix blocking issues 1-3, ideally applying notes 1 and 4 as well, keeping the changes to eval/compare (or a new analysis script), tests and the EXP-015 record. Show the dry runs of all pre-registered analysis commands on a synthetic test_fast fixture. Then request Gate T QA attempt 2.
