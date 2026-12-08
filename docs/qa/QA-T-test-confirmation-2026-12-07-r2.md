# QA verdict: Gate T (EXP-015 pre-registration + code, before any test-split evaluation) - PASS WITH NOTES

Reviewer: independent QA, attempt 2, 2026-12-07. Commit under review: d1239ea (attempt 1 reviewed f4128f9), branch feat/scalable-teams.
No test-split evaluation was run against real runs or the repository ledger. `results/eval_ledger.jsonl` had md5 804d5e14b4b802230ab733e30ab6ae7b and 0 `test_fast`/`test_bullet` lines before and after this review. `git status` stayed clean. All probes ran on a synthetic test_fast fixture (validation files relabelled, built in the scratch directory with the agent's `make_fixture.py`), or on a `git archive` export of HEAD in the scratch directory. The suite ran with `DRONE_EVAL_LEDGER` unset.

## Gate criteria
- [x] **Blocking 1 (H4 command at a later evaluation commit): resolved.**
  - I ran the pre-registered H4 command with `--eval-commit <full sha>` on the fixture for all 3 rungs × sampled/mode. All 6 exit 0. Without the flag, the same command is refused ("different git commits").
  - The flag changes only the commit check, not the analysis. At n4_s48 sampled, the summary with `--eval-commit` (evaluations at d1239ea) equals the summary of an identical fixture evaluated at the training commit 57799cb and run without the flag. All keys are equal except `git_commits`, `inputs` and `provenance`.
  - Re-running the real validation H4 compare at n4_s48 (no flag) reproduces the committed results/exp012/ft_vs_zero_n4_s48_sampled/summary.json. Only `provenance` differs.
- [x] **`--eval-commit` is not a loophole.** I ran CLI probes (scratchpad `qa2_probes.py`) on copies of the fixture. Every attempt to break a rule was refused:
  - one scripted evaluation at another commit (P1);
  - one RL evaluation left at the training commit (P2);
  - one RL evaluation with no commit (P3);
  - an evaluation commit that is an ancestor of training, 57799cb~1 (P4: "not ancestors");
  - an unknown 40-hex sha (P5: git returns 128, refused);
  - one training manifest at another commit (P6);
  - a second (resume) training manifest at another commit (P11);
  - a flag value that differs from the files (P7);
  - the flag combined with `--parent-commit` (P8);
  - a short sha or upper-case sha (P10).
  The unmodified fixture is accepted (P0). 57799cb and 44f8a11 are both ancestors of HEAD.
- [x] **Blocking 2 (surviving decision mutants): resolved.** I re-inserted M11, M13, M20, M21 (HR1 and HR2 seed) and also M10, M12 and the interaction sign in a scratch export. All were caught.
- [x] **Blocking 3 (interrupted-run rule): resolved.** The record now says: a single re-run with `--i-know-this-reuses-test` (ledger `reuses_test` is set), only for an evaluation that wrote no output, with every use listed. This matches `ledger.check`/`begin`.
- [x] **Notes from attempt 1.**
  - Note 1 (M07): now caught; the test matches "full test_fast split".
  - Note 2: `_check` now requires the ids to lie inside the split range. B4 and CEM must match F's ids (`exp014_baselines` line 99), and the radio script matches F's ids too, so the range check covers all three analyses.
  - Note 4: the ledger, `DRONE_EVAL_LEDGER` unset and the commit are stated (section "Evaluation commit E").
  - Note 6: D-033 added.
  - Notes 3, 5 and 7 were optional and are still open.
- [x] **Suite.** I ran the full suite. The only failures are the 6 machine-specific D-025 goldens (test_g1 b3bd823, test_g1t a44b784, test_g1t_hard_and_ablation 158a0e3, test_g2 flag-off, and the 2 test_private_reports tests). test_exp015, test_eval_integrity, test_rung_baselines and test_map_size all pass.
- [x] **Validation outputs unchanged.** I re-ran exp012_transfer and exp014_baselines (sampled and mode, md and json) and exp015_radio on validation at HEAD. All 10 files are byte-identical to the committed results/exp012, results/exp014 and results/exp015 files.
- [x] **All pre-registered analysis commands can be run.** On the fixture with `--split test_fast`, all 12 exit 0: 6 H4 compare commands, plus transfer, baselines and radio for sampled and mode.
- [x] **Equivalence.** Not re-run. Since f4128f9, only eval/compare.py (the commit check) and the exp012 `_check` changed. No simulator, belief, policy or evaluation-loop code changed, so results/exp015/equivalence_head_gate_t.json (46/46) still applies.

## Blocking issues (must fix before PASS)
None.

## Non-blocking notes
1. **Three `--eval-commit` mutants survive** (scratch export, test_exp015 + test_eval_integrity + test_rung_baselines + test_map_size):
   - E08: `_git_is_ancestor` returns `returncode != 1`, so git errors such as an unknown commit are accepted.
   - E11: the scripted entry in `eval_src` is dropped from `load()`, so scripted evaluations are not commit-checked.
   - E12: the RL `eval_src` is taken from the flag instead of the file header.

   The real code is correct: my CLI probes P1, P2, P5 and P7 refuse each of these cases. The tests only miss the wiring. Because the code is frozen from Gate T to E, this does not block. Suggested tests: in the end-to-end `--eval-commit` test, re-write one scripted header and one RL header to another commit and expect "another commit"; and assert `not _git_is_ancestor("0"*40, head)`.
2. **E15 survives:** the range check `ids.max() >= high` changed to `> high`, so an id equal to the upper bound would be accepted. This is only theoretical (`id_header` validates ids at write time). Optionally add a boundary case.
3. **"Clean commit E" is not machine-checked.**
   - compare does not look at `git_dirty`. Probe P9: a dirty evaluation header is accepted. This was already true before Gate T.
   - `results/eval_ledger.jsonl` is tracked, so after the first test evaluation every later header will have `git_dirty: true` simply because the ledger has a new line.

   At EXP-015 QA I will check the following. Stating them in the record now would help:
   - (a) `git diff d1239ea E` touches only docs/ (code identical to the Gate T commit), and every one of the 84 test headers has `git_commit == E`;
   - (b) before each evaluation, `git status --porcelain --untracked-files=no` shows at most `results/eval_ledger.jsonl`;
   - (c) every `reuses_test` start line has no earlier `done` line for the same key.
4. `--eval-commit` accepts any descendant of the training commit. The "code identical to Gate T" condition rests on the record, not on code. Note 3(a) covers it.
5. Still open from attempt 1: notes 3 (non-decision survivors M16/M17/M26/M27), 5 (bare-hash keys written before Gate T are not matched by `check`) and 7 (`DRONE_EVAL_LEDGER` overrides the monkeypatched ledger path in tests).

## Re-checked numbers
- Exploratory validation radio table, re-run at HEAD, byte-identical to the committed file:
  - HR1: +0.12 [-0.61, +0.85] / +0.73 [+0.10, +1.35] / +1.02 [+0.40, +1.64]
  - HR2: +1.21 [+0.55, +1.86] / +1.46 [+0.92, +1.99] / +1.41 [+0.90, +1.91]
- EXP-012 transfer and EXP-014 baselines tables (sampled and mode): byte-identical.
- EXP-012 H4 at n4_s48 sampled (validation, compare without the flag): reproduces the committed summary.json except `provenance`.
- `--eval-commit` path vs. the evaluate-at-training-commit path on the same synthetic data: identical analysis output. Example: F - Z = -0.218 [-0.748, +0.307], 3/4 seeds, no claim. These are synthetic fixture numbers, not test results.

## Claims assessment
- No results claims are made at Gate T. The exploratory validation radio results remain correctly labelled as post hoc.
- "Pre-registered commands produce the decisions": supported (all 12 dry-run, H4 included).
- "`--eval-commit` keeps one evaluation commit and one training commit that is its ancestor": supported (unit tests plus the CLI probes above).
- "M11, M13, M20, M21 caught": supported (reproduced).
- "Validation outputs byte-identical": supported.

## Next allowed step
- Gate T passes. Make commit E (the commit that records this verdict; it changes docs only). Then run the EXP-015 test_fast evaluations exactly as pre-registered: scripted first, then learned, at E, in this worktree, with `DRONE_EVAL_LEDGER` unset. Then run the pre-registered analyses with `--eval-commit <E>` for H4, write the record, and request EXP-015 QA. Applying notes 1-3 (tests only, or record wording) is optional. Any code change after E would make the code differ from the Gate T code and would need another Gate T review.
