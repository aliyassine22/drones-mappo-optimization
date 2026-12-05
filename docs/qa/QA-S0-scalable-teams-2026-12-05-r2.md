# QA verdict: Gate S0 (scalable-teams infrastructure, branch feat/scalable-teams, attempt 2: 0691017) - PASS WITH NOTES

Reviewer: independent QA, 2026-12-05. Reviewed `git diff a57a6cf..0691017` (81ed432 fixes, 0691017 D-025), plus the attempt 1 report (docs/qa/QA-S0-scalable-teams-2026-12-05.md). Base: untouched e89ba02 checkout in the session scratchpad. Python: `.venv` (3.12.4, torch 2.5.1+cu118, NumPy 1.26.3). I edited no source, test, config, experiment or status file. Mutation testing was done in a `git archive 0691017` copy outside the repo (scratchpad `mut2/`, harness `mutate2.py`).

FAIL count for Gate S0: 1 of 3. This attempt passes. All four blocking issues from attempt 1 are fixed or resolved by the user. Every mutant I named is now caught. Since attempt 1, the only change in package code is a docstring in `sim/team.py`.

## Gate criteria (docs/SCALABLE_TEAMS_PLAN.md "Rules"/"Design", D-021 to D-025)
- [x] **G-1. With `drones=3` and the flags off, the code is bit-identical to e89ba02.**
  - Since 61c188d, the diff to `algos/ belief/ sim/ eval/ baselines/ configs/` is only the `sim/team.py` docstring (`git diff 61c188d..0691017 --stat`). No test or package module imports `cloud/` (grep). So the cloud/ change cannot affect anything under test.
  - I re-ran `experiments/s0_equivalence.py` fresh at e89ba02 and at 0691017. Result: **46 identical, 0 different**.
  - My fresh head file also equals the committed `results/s0/equivalence_base_e89ba02.json` and `equivalence_head.json` (46/46 each).
  - QA's own 87-fingerprint differential check from attempt 1 still applies, because the package code has not changed since.
- [x] **G-2. Full suite: exactly the 6 D-025 golden failures and nothing else.** I ran `pytest -p no:cacheprovider -q -rfE` at 0691017 (21.6 min):
  - **363 pass, 6 fail, 0 errors, 0 skipped** (369 = 363 at a57a6cf plus 6 new tests).
  - The 6 failures are exactly the D-025 list: test_g1 b3bd823, test_g1t a44b784, test_g1t_hard 158a0e3, test_g2 flag-off, and 2 in test_private_reports.
  - Their assertion messages (computed vs. stored hash tails) are character-identical to my attempt 1 runs at e89ba02 and at a57a6cf.
  - Under D-025 (the user's decision, recorded in docs/DECISIONS.md), these 6 tests do not gate on this laptop. The required replacement is the same-machine equivalence (G-1), which holds.
- [x] **G-3. Nested team sizes; each link loses exactly 25 slots.** Unchanged since attempt 1 (PASS there). The wording fix is correct: `sim/team.py` docstring, plan, and EXP-011 now say that starts are re-spaced for each team size.
- [x] **G-4. Size-free networks behind flags; refusals.** Unchanged (PASS in attempt 1). New test `test_pooled_channels_are_mean_and_max_...` checks the pooled critic's global/mean/max channels and the separate extra-report stream. It catches M17 (sum instead of mean) and M08 (extra reports reuse drone 0's stream).
- [x] **G-5. Evaluation and compare plumbing.** Unchanged. Gate 1 can still be run against the a44b784 parent runs (attempt 1).
- [x] **G-6. EXP-011 pipeline is safe to launch.**
  - Provenance chain, end to end:
    - `algos/train.py` writes `done.json` with `final_sha256 = file_sha256(final.pt)`, only when the budget is reached.
    - `eval_transfer` copies `final.pt` **and** `done.json` (cloud/modal_runs.py:201).
    - `rl_eval` evaluates `run/final.pt` by default (never checkpoint.pt) and records `checkpoint_sha256` of that file.
    - `exp011_transfer.load_size` refuses a missing `done.json` and refuses a hash mismatch.
  - So a stale or foreign checkpoint, or a stale `eval_validation_*.json` that the "exists" skip keeps, is refused at analysis time.
  - Scripted references at each size are written to `exp011/n<k>/scripted/eval_validation_{b1_sweep,b2_greedy,b2_radio_greedy}.npz`. These are exactly the names `exp011_transfer` reads; I checked the file names from a real `scripted_eval --drones 6` run.
  - H2 now uses the best of B1/B2/B2r per size. The pre-registration amendment is dated, says it was made before any run, and is listed under "Deviations". No EXP-011 result exists (Results: "not yet run").
  - Pilot smoke check (scratch dir, CPU, not a result): `algos.train --config configs/g1t_noid.yaml --seed 900 --stop-after-updates 1` starts and completes one update. KL 0.0037, clip 0.017, entropy 2.19, explained variance 0.74, no NaN.
- [x] **G-7. Leakage at other team sizes.**
  - New test `test_lossy_radio_local_beliefs_equal_own_scans_plus_delivered_records_with_five_drones[scattered|burst25|reliable]`. The oracle is built with `apply_misses` only, from the drone's own scans plus the records delivered *to it*. It applies each (mission, dst, src, stamp) once at the cell centre and does not depend on `apply_records`. The test asserts that drones 3 and up actually receive records.
  - This closes the radio-on gap and catches M06 and M06c (see the mutation table).
- [x] **G-8. Trainer normalisations for n ≠ 3.** Correct by inspection, still untested. This is owed before EXP-012 (not on the EXP-011 path: training is at 3 drones).
- [x] **G-9. Research hygiene.** EXP-011 has a hypothesis, parent, seeds, budget, rules, pilot and deviations, all written before any run. There is one research change (`actor.no_drone_id`). D-025 is recorded with its rationale and the user as the source.
- [x] **Modal worktree change keeps the pinned-commit guarantees** (by reading; nothing was built).
  - `_git_dir()` returns `git rev-parse --git-common-dir` resolved against ROOT. Here that is `C:/Users/User/Desktop/rl-drones/.git` (absolute, from a worktree) or `.git` (relative, from the main checkout). `ROOT / out` handles both.
  - This is the **same directory** that `ROOT/.git` pointed to for every earlier main-checkout launch. So the image receives the same content as before, and it holds every commit, including the worktree's.
  - `COMMIT` is still `git rev-parse HEAD` in ROOT (the worktree's HEAD) or `DRONE_COMMIT`.
  - The image still runs:
    - `git checkout -f COMMIT && git reset --hard COMMIT`;
    - `test "$(git rev-parse HEAD)" = COMMIT`;
    - the clean-tree check `git status --porcelain --untracked-files=no`.
  - The copied main-checkout HEAD and index are overwritten by checkout/reset. The `worktrees/` metadata and `extensions.worktreeConfig` (no `config.worktree` exists) do not touch the working tree of `/root/repo`.
  - The `modal.is_local()` guard is needed. In the container, ROOT resolves outside any git repository, so an unguarded `git rev-parse` with `check=True` would crash at import. The image definition already differed remotely (`COMMIT = ""`), so a remote-only placeholder path is the existing pattern.

## Blocking issues (must fix before PASS)
None.

## Non-blocking notes
1. **D-025 rationale vs. the record.**
   - D-025 says the fingerprints were "most likely recorded on the other laptop". But docs/qa/QA-EXP009-EXP010-2026-12-04.md reports the full suite green (324/324) on 2026-12-04, and attempt 1 understood that run to be on this machine. I cannot verify which laptop that QA ran on. The decision is the user's and is valid either way.
   - Consequence: on this laptop, **every later increment that touches shared code must repeat the same-machine base-vs-branch equivalence** (s0_equivalence or an extension of it). A green suite minus 6 is not enough by itself. Please state this standing requirement in the workflow for S1 onward.
2. **EXP-011 "What would count against the setup" is slightly stale.**
   - It still says "golden-parent equivalence" and "radio-off local belief" only. It should say "same-machine base-vs-branch equivalence (D-025)" and also mention the radio-on 5-drone oracle test.
   - The Gate 1 bullet for `g1t_noid − g1` names the parent (515a5b0) but not the command. Write the exact `eval.compare` invocation before running it.
3. **`exp011_transfer --seeds` can be overridden, and the rule is `seeds_better == len(seeds)`.**
   - Running with fewer seeds would weaken the pre-registered "4 of 4" without any warning.
   - Suggested: refuse any seed set other than {0, 1, 2, 3}, or print a warning that the result is off-protocol. Reporting must use the default.
4. **Mutants still surviving, none on the EXP-011 path.**
   - M03, M04 and M05 (PPO, weighted-term and KL denominators use 3) are owed before EXP-012.
   - M07 (report rows use `VIEWERS`) survives every non-golden test. At n = 3 it is equivalent, and only the D-025 golden `test_private_reports::..._fff77cd` "catches" it, which here fails anyway. A private-variant test at n ≠ 3 is owed before any private run at another size.
5. **The oracle test uses `resample=False`, but transfer evaluation resamples.** Per-viewer resampling streams do not depend on team size and are tested at n = 3. This is acceptable, but a resampling case at n = 5 would be cheap to add.
6. **`cloud/modal_goldens.py`** is a diagnostic script. Keep it in `cloud/` (not the package). Its docstring could note that D-025 superseded its purpose.
7. **Process.** The caller told me not to edit any file other than this report, so I did **not** update the QA column of docs/STATUS.md. The implementation agent should set it to "PASS WITH NOTES, attempt 2 (docs/qa/QA-S0-scalable-teams-2026-12-05-r2.md; earlier FAIL: docs/qa/QA-S0-scalable-teams-2026-12-05.md)".

### Mutation results (0691017 copy, against tests/test_scalable_teams.py unless noted; unmutated: 45/45 pass)
| Mutant | Result |
|---|---|
| M06 belief dedup key uses 3 | caught (lossy 5-drone oracle) |
| M06b no dedup across calls | caught by tests/test_belief.py::test_records_are_applied_once |
| M06c records applied to receiver 0 | caught (oracle) |
| M08 extra private reports reuse drone-0 stream | caught (pooled/extra-reports test) |
| M15 H2: 3 of 4 seeds | caught |
| M16 H2: mean instead of upper bound | caught |
| M16b H2: lower bound instead of upper | caught |
| M17 pooled mean → sum | caught |
| M23 done.json hash check removed | caught |
| M24 missing done.json tolerated | caught |
| M25 H2 worst reference (max) | caught |
| M26 H2 fixed reference B2r | caught |
| M27 eval_transfer stops copying done.json | caught (test_modal_transfer_copies_done_json) |
| M07 report rows use VIEWERS | survives non-golden tests (note 4) |

## Re-checked numbers
| Item | Reported | Reproduced by QA |
|---|---|---|
| s0_equivalence e89ba02 vs 0691017 | 46/46 identical | 46/46 (fresh runs of both); head file also equals both committed JSONs |
| Full suite at the branch | only the 6 D-025 golden failures | 363 pass, 6 fail; the same 6, with identical computed values to base e89ba02 |
| Scripted references at 6 drones, 200 validation missions (basis of the H2 amendment) | "B2 beat B2r at 6 drones" | B1 16.560 / B2 15.848 / B2r 15.904 s, equal to attempt 1 to the last digit; B2 < B2r confirmed |
| g1t_noid pilot path | starts, healthy | 1 CPU update: KL 0.0037, clip 0.017, entropy 2.19, explained variance 0.74, no NaN (smoke check, not a result) |

## Claims assessment
1. done.json copied and required → **supported** (code, test, M23/M24/M27 caught).
2. 5-drone radio-on belief oracle test catches M06 → **supported**.
3. H2 tests can fail; rule = best of B1/B2/B2r, 4/4 seeds, upper bound below 0 → **supported** (M15, M16, M16b, M25, M26 caught). The amendment was made before any run → **supported** (no EXP-011 results or runs exist).
4. Golden tests: machine-specific, ignored on this laptop (D-025) → **accepted as the user's decision**. QA verified the "nothing else fails" part and the same-machine equivalence that replaces the goldens.
5. Modal scripts work from a worktree with the pinned-commit guarantees kept → **supported by reading** (not built).
6. EXP-011 has no claims yet; nothing to assess.

## Next allowed step
- Gate S0 passes. The implementation agent may run the **EXP-011 pilot** (seed 900, 10 updates, local GPU, not a result). If it is healthy, it may launch the EXP-011 runs exactly as pre-registered: 4 training runs on Modal, then `--transfer g1t_noid:2,4,5,6` and the scripted references, within the $30 of D-024.
- Before the runs are analysed, apply notes 2 and 3 (wording, exact Gate 1 commands, seed-set guard). These are cheap and do not affect the training runs.
- Notes 4 and 5 are owed before EXP-012 or any private-variant run at n ≠ 3.
