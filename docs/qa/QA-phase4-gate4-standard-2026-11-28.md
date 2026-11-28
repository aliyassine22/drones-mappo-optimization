# QA verdict: Phase 4 Gate 4, standard task (EXP-001, seeds 0–3) - FAIL

Reviewer: independent QA. Repo at 7afa2ae (`phase-4-baselines`). Every result was produced by code at b3bd823; `git diff --stat b3bd823 7afa2ae` touches only docs, `results/exp001/` and `cloud/modal_exp001.py`. Scope per D-008 and D-009: standard task, seeds 0–3. The hard task, the 5e6 check and B6/B7 seed 4 are deferred and are not failed here.

**Short version.**
- Every number in EXP-001 matches the compare outputs. I reproduced them in two ways: a byte-identical re-run of `eval.compare`, and my own recomputation from the raw npz files.
- The statistics, the claim rule and the 4-seed adjustment are applied correctly. No gain claim is made, and none is supported.
- No test split was used.
- PPO diagnostics meet the guide's thresholds in all 16 runs.
- The B1–B3 PyBullet targets reproduce exactly: 1200 of 1200 rows.
- B4 is the right parent for G1.

The FAIL is about the record and one untested rule, not the results:
- one statement about the learning curves is contradicted by the logs, and it is the statement that makes deferring the 5e6 check look safe;
- the record says some finished runs are reported when they are not;
- one interpretation about communication is not supported;
- the claim rule that D-008 introduces (4 of 4 seeds) has no test.

All four fixes are small: documentation, one compare call on data that already exists, and one unit test. No training is needed.

## Gate criteria

- [x] **Full test suite passes.** `.venv/Scripts/python -m pytest -o addopts="" -q`: 240 passed, 0 failed (11 min 55 s).
- [x] **Ported B1–B3 reproduce the reproduction targets on PyBullet (±3/300, ±0.3 s).** I re-ran `python -m eval.reproduce_legacy <policy> <scratch>` for all four policies on legacy seeds 2520000–2520299:

  | policy | detections (target) | mean capped time (target) | crashes | rows equal to target |
  |---|---|---|---|---|
  | lookahead | 286 (286) | 14.493 s (14.493) | 0 | 300/300 |
  | miss_likelihood | 289 (289) | 14.822 s (14.822) | 0 | 300/300 |
  | transit | 284 (284) | 14.555 s (14.555) | 0 | 300/300 |
  | fixed_scan | 274 (274) | 19.640 s (19.640) | 0 | 300/300 |

  The four `docs/reproduction_targets/*.csv` are byte-identical to `third_party/old-repo/drone-radio-flight/results/`. No earlier QA report had verified this criterion; it is verified now. B1 and B2 were verified by mission equivalence at Gate 2.
- [ ] **B4–B7 training curves, final evaluation table and seeds recorded in the experiment record.**
  - The table and the seeds are recorded and correct.
  - The training curves are not. They exist only as `log.jsonl` under `runs/`, which is git-ignored and copied from Drive. EXP-001 and `results/exp001/` hold no curve, and the one sentence that describes the curves is wrong (blocking 1).
- [x] **PPO diagnostics (approx-KL < 0.03 on average, clip fraction 0.05–0.3, explained variance rising, entropy decaying smoothly).** I recomputed these from the 16 `log.jsonl` files with my own script, not `eval.compare`:
  - **KL:** mean approx-KL 0.0052–0.0064; the largest single update is 0.011.
  - **Clip fraction:** mean 0.064–0.083. 21–31% of updates fall outside the band, every one of them below 0.05 and none above 0.3. Five to ten of these per run are among the first 10 updates (small early policy changes, not instability).
  - **Explained variance:** rises in every run. Quarter means for B4 go from 0.32–0.36 to 0.42–0.48; B6 ends at 0.55–0.61. B7 starts at 0.07–0.26 in the first quarter, and its first-10-update mean is −0.72 to −0.16.
  - **Entropy:** decays monotonically from 2.19 to 0.43–0.67. The largest change in one update is 0.099. The minimum in the first half of training is 1.07 or more, so there is no collapse.
  - **Other checks:** no NaN or Inf in any log field. Updates run 1..n with no gaps (144–157 updates). The final step count is 2,001,733–2,011,120 in every run.
- [x] **Evaluation split and provenance.** I checked all 32 RL npz files and 6 scripted npz files:
  - split is `validation` and the ids are exactly 20000000–20000999, identical in every file;
  - `actions` matches the file name;
  - `seed` and `method` agree across the header, `config.json` and `manifest_train.json`, and `run_dir` matches the local path;
  - commit b3bd823 with `git_dirty: false` in every train manifest and eval header;
  - no run resumed;
  - 16 distinct checkpoint hashes;
  - batch 100 on CUDA everywhere;
  - `capped_s == where(found, 0.5*time, 50)` in every file.
- [x] **No test-split use.**
  - No `*test*` npz exists anywhere under `runs/exp001`.
  - `run_queue` issues only `--split validation`.
  - Every header is validation.
  - Limitation: the Drive ledger (`exp001/eval_ledger.jsonl`) was not copied locally, so I could not read it (note 7).
- [x] **The pre-registered claim rule and the 4-seed adjustment are applied correctly.**
  - `claim_supported` requires the interval on the improving side and `agreeing >= ceil(0.8*seeds)`, which is 4 for 4 seeds.
  - No comparison has its interval on the improving side, so no claim is possible regardless of seed counts. The table's "no" is correct on both action rules.
  - However, no test covers the 4-seed case (blocking 4).
- [x] **The pre-registered sanity check holds (B4 beats B1 sweep on capped time).**
  - Each B4 seed beats B1 by 4.2–7.2 s.
  - With my two-level interval (B4 seeds and missions), B1 − B4 = 5.22 [3.74, 6.88]. The mission-only interval in the table is [4.20, 6.28].
- [x] **The deviation (D-008) is mostly handled honestly.**
  - It is recorded in the decision log and under Deviations, with its cause and timing.
  - The seed set 0–3 is the only one shared by all methods, so it leaves no freedom to pick seeds.
  - The stricter 4/4 rule is applied.
  - One promised item is missing (blocking 2).

## Blocking issues (must fix before PASS)

1. **Interpretation 5 says the learning curves "flatten from about update 50". The logs show B4 still improving at the end of training, and the curves are not in the record.**
   - Training-rollout capped time for B4 falls from 24.95 / 25.63 / 26.27 / 26.51 s (updates 45–55) to 23.45 / 23.12 / 21.56 / 23.54 s (last 10 updates), seeds 0–3.
   - A linear fit over the last 50 updates gives −2.3, −3.5, −2.4 and −3.2 s per 100 updates. It is negative in all four B4 seeds, while the learning rate is decaying linearly to zero.
   - B5–B7 show the same pattern in 10 of 12 runs.
   - This matters because it is the basis for treating the 5e6 check as non-blocking.
   - **Smallest fix:**
     - Add a curve summary to `results/exp001/`, built from the existing `log.jsonl`: for example, per-update median and IQR over seeds of rollout `time_s` and `found` per method, as a figure or a table per 10 updates.
     - Reference it in EXP-001.
     - Replace the sentence with the measured fact: "B4 still improves at 2e6 steps (about 1.5–4.7 s after update 50; not converged)".
     - State in the Decision that G1 comparisons against B4 are at-budget comparisons (2e6 joint steps), not converged-performance comparisons.
2. **Finished results are said to be reported but are not.**
   - Deviation 3 and D-008 say that B4 and B5 seed 4 "are reported only in a supplementary 5-seed B4-vs-B5 table". STATUS says 18 runs finished.
   - No such table exists in `results/exp001/` or in EXP-001, and seed 4 is not in the local `runs/exp001`.
   - D-008 also calls B4 seed 4 part of the parent's five seeds.
   - Leaving out finished runs, while the record says they are included, is a reporting gap. This is the one part of the deviation handling that is not yet honest.
   - **Smallest fix:**
     - Run `eval.compare --methods b4 b5 --seeds 0 1 2 3 4 --baseline b4 --actions sampled` (and `mode`) on the Drive root at b3bd823.
     - Commit the outputs as `results/exp001/table_b4b5_5seed_{sampled,mode}.md` plus their summaries.
     - Add a three-line supplement to EXP-001 giving B4 and B5 seed-4 capped time and the 5-seed B4 mean ± SD.
     - Alternatively, if those evaluations do not exist, change Deviation 3 and D-008 to say so.
3. **Interpretation 3 ("the policies barely use communication … gives G3/G5 a measurable target") is not supported.**
   - On this task, the scripted planners that do use received scans also lose little under `off`. Off minus reliable capped time is:
     - CEM transit +0.26 s;
     - CEM lookahead +1.01 s;
     - CEM miss-likelihood −0.31 s;
     - radio-aware greedy +0.80 s;
     - B4 +0.53 s on average (per seed +1.50, −0.18, +0.73, +0.06, no interval).
   - A small `off` cost therefore does not show that B4 ignores communication. It is equally consistent with the standard task giving little value to communication (guide 7.2 and pitfall 8).
   - **Smallest fix:** reword it as an exploratory observation, for example: "the `off` radio costs B4 about 0.5 s, comparable to the scripted planners (−0.3 to +1.0 s); the standard task may leave little room for communication, so G3/G5 effects should be judged on the hard variant (guide 7.2)."
   - Make the same correction to the STATUS summary if it repeats this.
4. **The 4-of-4 claim rule has no test.**
   - The mutant `agreeing >= ceil(0.8*seeds)` → `agreeing >= 0.75*seeds` survives `tests/test_eval.py` and `tests/test_eval_integrity.py` (46 passed). With 5 seeds both rules require 4; with 4 seeds the mutant accepts 3.
   - The production code is correct, but D-008 and G1 rely on exactly this case.
   - **Smallest fix:** add a test in `tests/test_eval_integrity.py` checking that, for an interval on the improving side, `claim_supported(i, 3, 4, "lower")` is False and `claim_supported(i, 4, 4, "lower")` is True.
   - For contrast, a second mutant (baseline seed-average replaced by its first seed in `seeds_agreeing`) was caught.

## Non-blocking notes

1. **Interpretation 1 overstates the null result.** "Statistically indistinguishable" and "centralised critics … do not beat independent critics" read as evidence of no effect. With 4 seeds, the sampled intervals still allow differences of about ±1.1 to ±2.3 s. Write "no difference detected; the 95% intervals allow differences of up to about 1.6 s (B5), 2.3 s (B6), 1.6 s (B7)".
2. **"B7's mode-action advantage is consistent across seeds (4/4)".** By design, `seeds_agreeing` compares each B7 seed with the B4 seed average; seeds are not paired across methods (pre-run QA accepted this). Each B7 mode seed (22.2–24.1 s) is below the B4 mode mean of 24.74, but B4 seed 2 (21.66 s) is better than every B7 seed. Say "each B7 seed is below the B4 seed average" rather than "consistent".
3. **Interpretation 4.**
   - "Sampled beats mode by 1–3 s": the method means are 1.1–3.1 s, and individual runs range from −0.1 s (B7 seed 0) to +4.1 s (B6 seed 3).
   - "A symptom of weak coordination" is a hypothesis and should be worded as one.
4. **Scripted-vs-B4 intervals are mission-level only (B4 averaged over seeds), so they ignore B4's seed variance.** My two-level recomputation leaves every conclusion unchanged but widens the intervals:
   - B1 − B4: [3.74, 6.88];
   - B2 greedy − B4: [−2.05, 0.93];
   - B3 lookahead − B4: [−9.58, −6.94].

   Label the table's intervals as conditional on the B4 seeds, or switch to `two_level_difference`. Also, "0.65 s faster [−1.59, 0.31]" mixes a magnitude with a signed interval; write "−0.65 [−1.59, 0.31]".
5. **Interpretation 2 should mention detection.** B4 detects less often than both B1 sweep (+0.062 [0.034, 0.089] for sweep) and B2 greedy. "Greedy level" holds for capped time only.
6. **Deviation 3 says B6 seed 4 stopped at "about update 50 of 78".** Runs have 144–157 updates, so "78" looks wrong.
7. **Copy the Drive ledger `exp001/eval_ledger.jsonl` into `results/exp001/`** so that test-split non-use can be audited from the repository. Also keep a hashed, frozen copy of the raw `runs/exp001` files, because `runs/` is git-ignored.
8. **With paired-by-seed resampling (not the pre-registered method), B6 mode would be worse than B4: +1.45 [0.02, 2.93].** The pre-registered unpaired interval is [−0.65, 3.82]. Report the pre-registered one, as done. This is mentioned only because B6 is the weakest baseline under mode actions.
9. **B4 has the largest seed SD** (1.31 s; seed 2 at 20.45 s versus 22.8–23.4 s for the others). G1's 4-of-4 rule against the B4 seed average will be noisy; expect inconclusive results to be common.

## Is deferring the owed items safe?

- **Hard-task baselines: safe for G1, not for G3/G5.**
  - On the standard task the learned methods detect about 0.75, so RL is not saturated, and G1 is compared with B4 on the same task.
  - Given blocking 3, any communication increment (G3, G5) should not be judged before the hard-task baselines exist. D-009 currently only requires them "before any hard-task or final-table claim"; extend it to "before G3".
- **5e6 B4 check: partly unsafe.** B4 is not converged at 2e6 (blocking 1). A G1 "gain" at 2e6 could be a learning-speed effect rather than a better final policy. Deferral is acceptable only if every G1 claim is worded as "at 2e6 joint steps". The 5e6 check should come before any claim about final performance, or before the gap to CEM is attributed to the method rather than the budget.
- **B6/B7 seed 4: safe for G1**, which compares only with B4. It is needed before any G2 claim relative to B7, the existing learned-credit approach.
- **Seeds for G1 have no recorded user decision.** The guide (section 8, step 5) asks for full runs with 5 seeds. D-008 and D-009 cover EXP-001 only, yet the Decision says "G1 runs use the same seeds 0–3". Since B4 has seeds 0–4, either run G1 on 5 seeds against B4 seeds 0–4, or record a user decision for 4 seeds before the G1 full run.

## Re-checked numbers

| item | reported | reproduced |
|---|---|---|
| `eval.compare` sampled (b4–b7, seeds 0–3) | `results/exp001/table_sampled.md`, `summary_sampled.json` | Re-run into the scratchpad at 7afa2ae: `table.md` byte-identical after the header lines; `summary.json` identical except `provenance` |
| B4 / B5 / B6 / B7 capped time, sampled | 22.37±1.31 / 22.55±0.42 / 23.10±0.78 / 22.20±0.84 | 22.374±1.311 / 22.552±0.417 / 23.100±0.779 / 22.198±0.840 (own script from npz; per seed B4 22.79, 22.87, 20.45, 23.38) |
| Mode capped time | 24.74 / 24.87 / 26.19 / 23.31 | 24.739 / 24.869 / 26.189 / 23.309 |
| Differences vs B4 and intervals | table above | Identical in the compare re-run. Own seed-paired variant (not pre-registered): B5 +0.18 [−1.20, 1.73], B6 +0.73 [−0.53, 1.99], B7 −0.18 [−1.70, 1.33] |
| Scripted references | B1 27.59, B2 21.72/21.81, B3 14.07/14.01/14.93 | 27.594, 21.720/21.814, 14.074/14.011/14.929 |
| PPO diagnostics | KL 0.0052–0.0064, clip 0.064–0.083, 69–79% in band, entropy final 0.43–0.67, EV last10 0.44–0.60, B7 EV first10 −0.72..−0.16 | Same (own script); out-of-band updates are all below 0.05 |
| Per-radio "off" costs | B4 0.4–0.6, B5 ≈1, B6 ≈1.5, B7 ≈0.3 s | B4 0.50–0.63, B5 0.78–1.09, B6 1.32–1.65, B7 0.17–0.48 s (vs each other radio) |
| PyBullet reproduction | 286, 289, 284, 274 /300; 14.493, 14.822, 14.555, 19.640 s | Identical, 1200/1200 rows equal |

Mutation spot-check (scratch copy from `git archive HEAD`):
- claim threshold `ceil(0.8*n)` → `0.75*n`: **survived** (blocking 4);
- baseline seed average → first seed in `seeds_agreeing`: caught.

## Claims assessment

- B5 better than B4 (capped time, sampled) -> **not supported**, +0.18 [−1.07, 1.60], 2/4 seeds.
- B6 better than B4 -> **not supported**, +0.73 [−0.65, 2.25], 1/4.
- B7 better than B4 -> **not supported**, −0.18 [−1.57, 1.38], 3/4. Mode: −1.43 [−3.29, 0.76], 4/4 against the B4 seed average; a hint only, as the record says.
- "B4–B7 are statistically indistinguishable" -> **inconclusive** (no difference detected; the intervals allow differences of about 1.5 s; note 1).
- B4 beats B1 sweep on capped time -> **supported**, 5.22 [4.20, 6.28] mission-level, [3.74, 6.88] two-level, 4/4 seeds.
- B2 greedy versus B4 on capped time -> **no difference supported**, −0.65 [−1.59, 0.31]. Greedy detection is higher, +0.031 [0.007, 0.053] (secondary).
- B3 CEM much better than B4 -> **supported**, −7.4 to −8.4 s, all intervals exclude zero, also two-level.
- "Policies barely use communication; a measurable target for G3/G5" -> **not supported** (blocking 3).
- "Learning curves flatten from about update 50" -> **contradicted by the logs** (blocking 1).
- B4 as parent for G1 -> **sound**.
  - It is the guide's designated main baseline, with healthy diagnostics and 4 (5) seeds.
  - No alternative beats it, and it sits inside the B4–B7 band.
  - Conditions: G1 claims are at the 2e6 budget, and the seed count is decided (see the deferral section).

## Next allowed step

- Gate 4 (standard task) is **FAIL**, attempt 1 of 3. G1 must not start yet.
- The implementation agent should fix blocking issues 1–4. All are documentation, one `eval.compare` run on existing Drive data, and one unit test; no training and no change to learning code. Then request re-review.
- Fixing notes 1–9 at the same time is recommended.
