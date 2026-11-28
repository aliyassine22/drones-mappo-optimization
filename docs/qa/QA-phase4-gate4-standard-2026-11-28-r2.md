# QA verdict: Phase 4 Gate 4, standard task (EXP-001, seeds 0–3), attempt 2 - PASS WITH NOTES

Reviewer: independent QA. Repo at 023b8ca. This is a re-review of attempt 1 (`docs/qa/QA-phase4-gate4-standard-2026-11-28.md`, FAIL, blocking issues 1–4).
- `git diff --stat b3bd823 023b8ca -- eval algos sim belief baselines configs` is empty, so b3bd823 is still the code behind every result.
- The fix commit touches only docs, `experiments/learning_curves.py` (new), `results/exp001/` and one new test.
- Scope is unchanged (D-008, D-009): standard task, seeds 0–3. The hard task, the 5e6 check and B6/B7 seed 4 are deferred and are not failed here.

**Short version.** All four blocking issues are resolved:
1. The learning-curve summary exists and is reproducible byte-for-byte. The "flatten" claim is gone, and the record and Decision now say B4 is not converged at 2e6 joint steps.
2. The 5-seed B4-vs-B5 tables exist, were made on a clean tree, and reproduce exactly.
3. Interpretation 3 is now exploratory and correctly cites the scripted planners.
4. The new 4-of-4 test kills the mutant that survived in attempt 1.

The full suite passes (241 tests). No new blocking problem was found.

## Gate criteria
- [x] **Full test suite passes.** `.venv/Scripts/python -m pytest -o addopts="" -q -p no:cacheprovider`: 241 passed, 0 failed (9 min 46 s). This matches the reported `runs/pytest_gate4.xml` (241 tests, 0 failures, 0 errors).
- [x] **B1–B3 reproduce the PyBullet targets.** Verified in attempt 1 (1200/1200 rows equal). The code is unchanged since then.
- [x] **B4–B7 training curves, final table and seeds recorded in the experiment record** (attempt-1 blocking 1).
  - `results/exp001/learning_curves.md` is referenced from EXP-001 Results. My re-run of `python -m experiments.learning_curves --root runs/exp001 --methods b4 b5 b6 b7 --seeds 0 1 2 3` is byte-identical to the committed file.
  - Script review (`experiments/learning_curves.py`):
    - `time_s` in `log.jsonl` is `env.time.mean()*0.5`. `env.time` starts at HORIZON and is set only on detection (`sim/env_core.py:59,160`), so it is capped time, as labelled.
    - The moving average and `searchsorted` lookup are correct, because updates are contiguous 1..n in every log.
    - The slope is a least-squares fit over exactly the last 50 updates.
  - The record's numbers match the table:
    - update-50 value 25.8–26.8 s, end value 21.6–23.5 s;
    - drop after update 50 of 2.3–5.2 s;
    - B4 slopes −2.27 to −3.52 s per 100 updates;
    - 10 of 12 B5–B7 runs have a negative slope (b5/seed0 and b6/seed0 are positive).
  - Interpretation 5 and the Decision now say "at 2e6 joint steps" and "not converged".
- [x] **PPO diagnostics.** Unchanged from attempt 1 for the 16 runs. The two newly added seed-4 runs are also healthy:
  - B4 seed 4: 143 contiguous updates, 2,003,522 steps; mean KL 0.0058 (max 0.0093), clip fraction 0.074, final entropy 0.49, EV last 10 updates 0.41; no NaN.
  - B5 seed 4: 148 contiguous updates, 2,007,391 steps; mean KL 0.0065 (max 0.0100), clip fraction 0.083, final entropy 0.52, EV last 10 updates 0.46; no NaN.
- [x] **Evaluation split and provenance**, including seed 4.
  - B4 and B5 seed 4: the train manifest has commit b3bd823, `git_dirty: false`, CUDA, and the right seed and method.
  - The eval headers (`provenance`) have b3bd823 and `git_dirty: False`. Split is validation, the actions match the file name, the ids are exactly 20000000–20000999 (1000 unique), and the checkpoint hash is the same for sampled and mode.
  - `results/exp001/raw_files_sha256.txt`: `sha256sum -c` passes for all 98 files. It covers every raw run and scripted file under `runs/exp001`; only the derived `compare*/` outputs are excluded.
- [x] **No test-split use.** `results/exp001/eval_ledger.jsonl` has 84 entries:
  - all have `split: validation`;
  - `reuses_test: true` appears 0 times;
  - it covers 18 runs x 2 action rules plus the 6 scripted policies.
- [x] **Claim rule and the 4-seed adjustment are applied and now tested** (attempt-1 blocking 4).
  - New test: `tests/test_eval.py::test_claim_rule_with_four_seeds_needs_all_four`.
  - Mutation in a scratch copy from `git archive HEAD`: changing `agreeing >= np.ceil(0.8 * seeds)` to `agreeing >= 0.75 * seeds` in `eval/bootstrap.py:114` makes the new test fail (1 failed, 46 passed). In attempt 1 this mutant survived.
- [x] **Pre-registered sanity check (B4 beats B1 sweep).** It holds on 4 seeds and also on 5 seeds: 4.68 s, two-level interval [3.05, 6.39].
- [x] **Deviation handling** (attempt-1 blocking 2).
  - The supplementary 5-seed B4-vs-B5 tables exist: `results/exp001/table_b4b5_5seeds_{sampled,mode}.md` with their summaries and manifests.
  - They were produced at b831a13 with a clean tree, and that commit's code is the same as b3bd823.
  - Deviation 3 and D-008 now match what is reported.
  - An earlier run on a dirty tree (`runs/exp001/compare5_*`, 7afa2ae, dirty) has a table body identical to the clean run. Only the clean run is committed.
- [x] **Interpretation 3** (attempt-1 blocking 3).
  - It is now labelled exploratory. It says the small `off` cost is not evidence that communication is ignored, cites the scripted planners' −0.3 to +1.0 s change, and defers the question to the hard task before G3/G5.
  - The STATUS summary no longer makes the claim.

## Blocking issues (must fix before PASS)
None.

## Non-blocking notes
1. **The 5-seed supplementary table flags B2 greedy as better than B4, which the record does not mention.**
   - In `table_b4b5_5seeds_sampled.md`, the "Scripted references vs b4" section shows greedy − B4 = −1.20 [−2.12, −0.24], "scripted better: yes", and radio-greedy −1.10 [−1.97, −0.21]. This is mission-level, with B4 averaged over its 5 seeds.
   - My two-level recomputation with `eval.bootstrap.two_level_difference` gives greedy −1.20 [−2.81, 0.51] and radio-greedy −1.10 [−2.67, 0.56]. Both include zero.
   - So "about greedy level" still holds under the two-level interval. With seed 4 included, though, B4 is about 1.2 s behind greedy, and the mission-level interval excludes zero.
   - Add one sentence to the supplement, for example: "on 5 seeds B2 greedy is 1.2 s faster than B4 (mission-level [−2.12, −0.24]; two-level [−2.81, 0.51])".
2. **`experiments/learning_curves.py` has no docstrings on `read`, `summarise` and `main`, and has no test.** It is a reporting script outside the main package, and its output reproduces exactly, so this is minor. A one-line docstring on `summarise`, giving the meaning of `time_at` and of the slope units, would help.
3. **D-009 still lists the hard task as owed only "before any hard-task or final-table claim".** The "before G3/G5 are judged" condition is recorded in EXP-001 Interpretation 3 and in the OPEN_QUESTIONS follow-ups, but not in D-009 itself. Amend D-009 when it is next edited.
4. **There are uncommitted edits I did not review.** During this review, `docs/DECISIONS.md` (new D-010: seeds 0–3 for G1; new D-011: survival-weighted PPO terms for G1) and `docs/OPEN_QUESTIONS.md` (OQ-18 marked resolved) changed in the working tree. Both decisions are attributed to "User".
   - They are G1-scope and outside this gate, so I neither reviewed nor relied on them.
   - Before G1 starts, the user should confirm both decisions in their own words, and the decisions should be committed.
   - D-011 changes the PPO objective, so it must be covered by G1's spec-conformance and flag-isolation checks (with G1 off, results bit-identical to B4).
5. **Attempt-1 note 8 (paired-by-seed B6 mode interval) is left as reported.** This is acceptable, since the pre-registered interval is the one reported. Note 9 is now under Limitations.

## Re-checked numbers
| item | reported | reproduced |
|---|---|---|
| `results/exp001/learning_curves.md` | committed table | Re-run: byte-identical |
| 5-seed compare, sampled and mode | `table_b4b5_5seeds_{sampled,mode}.md`, summaries | My `eval.compare --root runs/exp001 --methods b4 b5 --seeds 0 1 2 3 4 --baseline b4 --actions {sampled,mode} --scripted runs/exp001/scripted` at 023b8ca: tables identical after the header lines; `summary.json` identical apart from `provenance` |
| B4 / B5, 5 seeds, sampled | 22.92 ± 1.66 / 22.59 ± 0.37; B5 − B4 −0.33 [−1.73, 1.19], 4/5 | From the npz: B4 per seed 22.793, 22.872, 20.448, 23.384, 25.091 → 22.918 ± 1.662; B5 22.586 ± 0.369; interval identical |
| B4 / B5, 5 seeds, mode | 25.60 ± 2.66 / 24.56 ± 1.35; −1.04 [−3.31, 1.50], 4/5 | 25.599 ± 2.659 / 24.561 ± 1.352; identical |
| B4 seed 4 raises the B4 mean by 0.55 s | 0.55 | 22.918 − 22.374 = 0.544 |
| Raw-file hashes | 98 entries | `sha256sum -c`: all OK; covers every non-derived file |
| Ledger | 84 entries, all validation | 84, all validation, 0 test reuse |
| Test count | 241 passed | 241 passed |

Mutation spot-check:
- claim threshold `ceil(0.8*n)` → `0.75*n`: **caught** by the new test.

## Claims assessment
Unchanged from attempt 1 for the 4-seed table. Added or changed here:
- "No difference detected between B4–B7; the intervals allow up to about 1.6 / 2.3 / 1.6 s" -> **supported as worded** (sampled intervals B5 [−1.07, 1.60], B6 [−0.65, 2.25], B7 [−1.57, 1.38]).
- B5 better than B4 on 5 seeds -> **not supported**: sampled −0.33 [−1.73, 1.19], 4/5; mode −1.04 [−3.31, 1.50], 4/5.
- "B4 is not converged at 2e6 joint steps" -> **supported**. The last-50-update slope is negative in 4/4 B4 seeds (training rollouts).
- "The off radio costs B4 about 0.5 s; this is not evidence that communication is ignored" -> **supported as an exploratory statement**. No interval is given and none is claimed.
- B4 beats B1 sweep -> **supported**: 5.22 [3.74, 6.88] two-level on 4 seeds; 4.68 [3.05, 6.39] on 5 seeds.
- Learned policies are "about greedy level" on capped time -> **supported under the two-level interval** (4 seeds [−2.05, 0.93]; 5 seeds [−2.81, 0.51]). The 5-seed mission-level interval excludes zero (note 1).
- B4 as parent for G1 -> **sound**, provided G1 claims are worded "at 2e6 joint steps".

## Next allowed step
- Gate 4 (standard task) is **PASS WITH NOTES**. Phase 5 G1 (expected-detection reward) may start on the standard task, with B4 as parent, per D-009.
- Conditions:
  - every G1 claim is stated "at 2e6 joint steps";
  - the user confirms and commits the uncommitted D-010 and D-011 before the G1 full run (note 4).
- Still owed, not blocking G1:
  - hard-task baselines, before G3/G5 are judged and before any hard-task claim;
  - the 5e6 B4 check, before any final-performance claim;
  - B6/B7 seed 4, before any G2 claim against B7.
