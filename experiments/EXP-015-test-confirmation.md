# EXP-015: test-split confirmation of the scaled-transfer results, and the radio analysis

- Date / author: 2026-12-07, implementation agent. **Pre-registration**, written before any test-split evaluation in this project (the ledger `results/eval_ledger.jsonl` has no `test_fast` line). It becomes final when Gate T (this record + its code) passes QA; later changes are recorded deviations.
- Branch `feat/scalable-teams`. User decision (D-032, 2026-12-07): "B, then A, then E": (B) a pre-registered no-radio comparison of F against the re-tuned CEM, (A) test-split confirmation, (E) push and open a PR. Choosing A is the user's explicit permission to use the test split for these methods.
- Validation results of every method below are known (EXP-012, EXP-014, and the post-hoc radio check in EXP-014 QA note 2). The test split is therefore the only place where B can be confirmatory.

## Question
1. **A:** Do the pre-registered per-rung decisions of EXP-012 (H2, H3, H4) and EXP-014 (F vs B4, F vs CEM) hold on the held-out test missions?
2. **B:** Is F's edge over the re-tuned CEM a communication effect? (HR1: without radio, which is faster? HR2: is F's gap to CEM larger without radio than with it?)

## Frozen methods (no training, no checkpoint selection; `final.pt` of each run)
At each rung 4 / 48 m, 5 / 54 m, 6 / 60 m:

| label | what | runs |
|---|---|---|
| Z (`g1t_sf`) | EXP-012 source S, zero-shot at the rung (the copy whose `final.pt` hash equals S's `done.json`) | seeds 0–3 |
| F (`g1t_sf_ft`) | EXP-012 fine-tuned | seeds 0–3 |
| B4 (`b4_sf`) | EXP-014 vanilla MAPPO trained at the rung | seeds 0–3 |
| B1, B2, B2r | Sweep, Greedy, Radio-aware Greedy at the rung | deterministic |
| CEM (`b3_lookahead_rt`) | Lookahead re-tuned at the rung (weights committed in 7b3cd9c) | deterministic |

Not in scope: Gate S and EXP-011 (3-drone source quality and transfer at 2–6 drones on the 42 m map), and the owed final test evaluation of the original project methods (STATUS). Those methods keep their unused test splits.

## Evaluation (fixed before any result)
- Split **`test_fast`**: all 600 missions (30,000,000–30,000,599) × 5 radio conditions (crossed), fast physics. Learned policies: **sampled actions primary, mode secondary**, batch 100, particles scaled with the map as in EXP-012. Scripted policies: deterministic.
- 36 learned evaluations × 2 action rules + 12 scripted, **local** (laptop RTX 3050 Ti, about 3 min per learned evaluation at 60 m), $0 Modal.
- **Evaluation commit E:** all 84 test evaluations run at one clean commit E, the first commit after Gate T passes (it records the QA verdict; code identical to the Gate T commit). They run in this worktree with `DRONE_EVAL_LEDGER` unset, so every ledger line goes to `results/eval_ledger.jsonl`, which is committed with the results. The training runs are older (EXP-012 S and F at 57799cb, B4 at 44f8a11; both ancestors of E). The evaluation code at E reproduces the EXP-012 and EXP-014 validation analyses byte for byte, and the same-machine equivalence is 46/46 (Gate T).
- Commands, per rung `n<k>_s<L>` (N drones, L m):
  - `python -m eval.rl_eval runs/exp012/n<k>_s<L>/<label>/seed<s> --split test_fast --actions {sampled,mode} --drones N --size L` for label in g1t_sf, g1t_sf_ft, b4_sf and s = 0–3.
  - `python -m eval.scripted_eval --split test_fast --policies b1_sweep b2_greedy b2_radio_greedy b3_lookahead_rt --drones N --size L --out runs/exp012/n<k>_s<L>/scripted`.
- **Ledger rule (code change at Gate T).** The ledger refuses a second test use of the same key. The key was the checkpoint hash (scripted: policy hash), which would refuse (i) the mode evaluation after the sampled one, (ii) Z at the second and third rung (one checkpoint deployed at three rungs), and (iii) B1/B2/B2r at the second and third rung (same code). The key is now `ledger.method_key`: hash | action rule | task variant | drones | map. A test split is still used **once per frozen method**, where a method is a checkpoint (or policy) deployed with one action rule at one team size and map (guide 9.1); a repeat of the same one is refused. Apart from the interrupted-evaluation rule below, `--i-know-this-reuses-test` is not used (D-033 records the definition of a frozen method).
- **Interrupted evaluations:** an evaluation that stopped without writing its output file is re-run once with `--i-know-this-reuses-test`. The ledger's start line is written before the run, so the flag is needed. This is the only allowed use of the flag in EXP-015, and the record lists every use (ledger line ids). An evaluation that wrote its output is never re-run.

## Decision rules (pre-registered)
### A: confirmation (the original rules, applied unchanged to test_fast)
- **H2 / H3 (transfer), per rung, Z and F:** `python -m experiments.exp012_transfer --root runs/exp012 --rungs 4@48 5@54 6@60 --split test_fast --actions sampled --out results/exp015/transfer_test_fast_sampled.md`. Reference R = the lowest-mean of B1, B2, B2r **on test_fast** at that rung (the original rule, applied to the split being analysed). Transfers iff the 95% mission-level interval lies below 0 and all 4 seeds are below R.
- **H4 (F − Z), per rung:** `python -m eval.compare --root runs/exp012/n<k>_s<L> --methods g1t_sf g1t_sf_ft --seeds 0 1 2 3 --baseline g1t_sf --actions sampled --split test_fast --scripted runs/exp012/n<k>_s<L>/scripted --policies b1_sweep b2_greedy b2_radio_greedy --eval-commit <E> --out results/exp015/ft_vs_zero_n<k>_s<L>_test_fast_sampled`. `--eval-commit` (added at Gate T attempt 2) lets all evaluations come from E while the training runs still share one commit, which must be an ancestor of E. Without it, compare refuses runs and evaluations from different commits. Gain iff the two-level interval lies below 0 and all 4 F seeds are below Z's mean.
- **EXP-014 (F vs B4, F vs CEM), per rung:** `python -m experiments.exp014_baselines --root runs/exp012 --rungs 4@48 5@54 6@60 --b4-seeds 0 1 2 3 --split test_fast --actions sampled --out results/exp015/baselines_test_fast_sampled.md`. Rules as in EXP-014.
- Mode: the same commands with `--actions mode`, secondary, no claims.
- **What counts as confirmed:** a validation decision is *confirmed* if the same decision (the same claim, or the same "no difference shown") follows on test_fast. If test and validation disagree, the **test result is the result** reported for that comparison, and the record says so. Nothing is re-tuned or re-trained after the test results.

### B: radio analysis (new; confirmatory on test_fast only)
`python -m experiments.exp015_radio --root runs/exp012 --rungs 4@48 5@54 6@60 --split test_fast --actions sampled --out results/exp015/radio_test_fast_sampled.md`. Per rung, F = seed mean of F seeds 0–3, C = re-tuned CEM, capped time, mission-level paired bootstrap (10,000 resamples, seed 0):
- **HR1 (radio off):** Δ_off = F − C on the `off` condition. **CEM faster** iff the 95% interval lies above 0 and all 4 F seeds' off means are above C's off mean; **F faster** iff below 0 and all 4 below; otherwise no difference shown.
- **HR2 (communication dependence):** per mission D = (F − C)_off − mean over reliable, scattered, burst5, burst25 of (F − C). **F's edge depends on communication** iff the 95% interval of mean D lies above 0 and each F seed's own D (averaged over missions) is above 0; **reverse** iff below 0 and all 4 below; otherwise not shown.
- Descriptive: F − C per radio condition with intervals; Bonferroni intervals (6 decisions, 99.17%) for HR1 and HR2.
- **What it does and does not show:** HR2 tests whether removing communication costs F more than it costs CEM (on validation, CEM's capped time varies by at most 0.5 s across radio conditions). It does not identify which messages matter, and it does not separate "F uses messages better" from "F relies on them more".

**Exploratory validation result (already seen, not a test of B):** `results/exp015/radio_validation_sampled_exploratory.md` (the same script, `--split validation`): HR1 +0.12 [−0.61, +0.85] (48 m), +0.73 [+0.10, +1.35] (54 m), +1.02 [+0.40, +1.64] (60 m); HR2 +1.21 [+0.55, +1.86], +1.46 [+0.92, +1.99], +1.41 [+0.90, +1.91], 4/4 seeds at every rung.

### Multiplicity
A: 9 (EXP-012) + 6 (EXP-014) per-rung decisions; B: 6. 21 decisions, no correction (as EXP-012 and EXP-014); claims per rung; an overall claim needs all three rungs. Bonferroni intervals for B are descriptive. The Gate S caveat (EXP-012) applies to every Z and F result.

## Budget
$0 Modal (local evaluation). About 3–4 hours of laptop time.

## Order of work
1. Code: `ledger.method_key`, `--split` in `exp012_transfer` / `exp014_baselines` (header split and mission-id range checked), `compare --eval-commit`, `experiments/exp015_radio.py`, `tests/test_exp015.py`. Validation outputs of EXP-012 / EXP-014 re-run byte-identical; suite; same-machine equivalence.
2. Gate T QA (this record + code).
3. Test-split evaluations (scripted, then learned), analysis, record, EXP-015 QA.
4. Push the branch and open a PR (E).

## Gate T QA history
- **Attempt 1: FAIL** (docs/qa/QA-T-test-confirmation-2026-12-07.md). Blocking: (1) the H4 compare command refuses evaluations at a commit other than the training commit; (2) mutants M11 / M13 (seed rules of HR1 "F faster" and HR2 "reverse") survived; (3) the interrupted-run rule contradicted the ledger. **Fixed:** `compare --eval-commit` (tests: refused without the flag, one later commit accepted, other commit / missing commit / non-ancestor / combination with `--parent-commit` refused) in the H4 commands; mirror tests for M11 and M13 and a test that `main()` uses 10,000 resamples and seed 0 (M11, M13, M20, M21 re-inserted: all caught); the interrupted-run rule rewritten. Notes: the split-check test matches the exact message; split checks also require mission ids inside the split's range; evaluation commit and ledger stated above; D-033. Dry run: all 12 pre-registered analysis commands (sampled and mode) run on a synthetic test_fast fixture (validation files relabelled in the scratchpad, never the repository ledger or runs/).

## Run record
- **Evaluation commit E = f2566c3** (docs-only against the Gate T code d1239ea: `git diff --stat d1239ea f2566c3` lists docs/STATUS.md and the QA report only). All 84 test evaluations (12 scripted, 72 learned) ran locally in this worktree with `DRONE_EVAL_LEDGER` unset, 00:41–07:29 UTC on 2026-12-07; every one exited 0 and wrote its output.
- **Scripted policy hashes:** B1/B2/B2r have different `policy_sha256` in the validation and test headers although the code is the same git blob: validation ran on Modal (LF line endings), test on this Windows checkout (CRLF, `core.autocrlf=true`), and the hash is over working-tree bytes. The re-tuned CEM's code and weight hashes match validation. Consequence: the scripted ledger guard is line-ending dependent (a checkout with other line endings would get another key); owed: hash normalised text.
- **Ledger:** 84 `start` + 84 `done` test_fast lines, one start per key (84 keys), `reuses_test` and `reuse_test_flag` false on every line; `--i-know-this-reuses-test` was never used (no interrupted evaluation). Committed with the results.
- **Headers:** all 84 have `git_commit` = E, `split` test_fast, full split, 600 missions. All record `git_dirty: true`: the runner's `git status` before each of its 75 commands (3 scripted commands of 4 policies each, 72 learned) showed nothing before the first one and only `results/eval_ledger.jsonl` (the ledger's own new lines) before every later one; the first evaluation is dirty for the same reason, since the ledger `start` line is written before the provenance is recorded (Gate T attempt 2, note 3). Runner script and log: `results/exp015/run_exp015_test.sh`, `results/exp015/test_runner.log` (per-evaluation git status lines).
- **Pause:** the laptop paused for about 4.7 h between the 60 m Z seed 1 mode evaluation (finished) and seed 2 sampled (started 07:22); no evaluation was interrupted.
- File hashes: `results/exp015/raw_files_sha256.txt` (168 evaluation files, 84 manifests, the ledger). The ledger entry is the CRLF working-tree hash (verifies on Windows checkouts); its git blob is 577fa00b….

## Results (test_fast, 600 missions × 5 radios, capped time in s; sampled primary)
Files: `results/exp015/transfer_test_fast_{sampled,mode}.md`, `ft_vs_zero_n<k>_s<L>_test_fast_{sampled,mode}/`, `baselines_test_fast_{sampled,mode}.md`, `radio_test_fast_{sampled,mode}.md` (+ `.json`).

### A: confirmation, decision by decision (sampled)
| comparison | rung | validation (EXP-012 / 014) | test_fast | confirmed? |
|---|---|---|---|---|
| H2 Z transfers | 4/48 | yes, −9.09 | **yes**, −10.21 [−11.58, −8.86], 4/4 (R = B2r 23.26) | yes |
| H2 Z transfers | 5/54 | yes, −9.35 | **yes**, −10.15 [−11.76, −8.58], 4/4 (R = B2 23.86) | yes |
| H2 Z transfers | 6/60 | yes, −9.46 | **yes**, −9.80 [−11.55, −8.07], 4/4 (R = B2 24.47) | yes |
| H3 F transfers | 4/48 | yes, −9.32 | **yes**, −10.46 [−11.85, −9.12], 4/4 | yes |
| H3 F transfers | 5/54 | yes, −10.22 | **yes**, −10.71 [−12.34, −9.12], 4/4 | yes |
| H3 F transfers | 6/60 | yes, −10.65 | **yes**, −11.19 [−12.97, −9.46], 4/4 | yes |
| H4 F − Z gain | 4/48 | no, −0.23 [−0.62, +0.13] | **no**, −0.25 [−0.69, +0.18], 3/4 | yes |
| H4 F − Z gain | 5/54 | **yes**, −0.87 [−1.39, −0.40] | **no**, −0.56 [−1.11, +0.04], 4/4 | **no** |
| H4 F − Z gain | 6/60 | yes, −1.19 [−1.94, −0.50] | **yes**, −1.39 [−2.23, −0.60], 4/4 | yes |
| F better than B4 | 4/48 | yes, −3.14 | **yes**, −3.38 [−4.15, −2.66], 4/4 | yes |
| F better than B4 | 5/54 | yes, −4.07 | **yes**, −3.83 [−4.53, −3.13], 4/4 | yes |
| F better than B4 | 6/60 | yes, −4.27 | **yes**, −4.38 [−5.17, −3.60], 4/4 | yes |
| F vs CEM | 4/48 | **F better**, −0.84 [−1.45, −0.24] | **no difference**, −0.62 [−1.38, +0.14], 4/4 below | **no** |
| F vs CEM | 5/54 | no difference, −0.43 | **no difference**, +0.20 [−0.48, +0.85], 0/4 below | yes |
| F vs CEM | 6/60 | no difference, −0.10 | **no difference**, +0.07 [−0.55, +0.67], 2/4 below | yes |

Capped time (test, sampled): F 12.80 / 13.15 / 13.28; Z 13.05 / 13.71 / 14.66; B4 16.19 / 16.98 / 17.65; CEM 13.42 / 12.95 / 13.21; best untuned heuristic 23.26 / 23.86 / 24.47. Detection: F 0.972 / 0.984 / 0.991, CEM 0.974 / 0.985 / 0.995, B4 0.946 / 0.959 / 0.975.

**13 of 15 decisions confirmed.** Two validation claims do not hold on test: the fine-tuning gain at 5/54 m (interval now crosses 0) and F better than CEM at 4/48 m (interval now crosses 0). Per the pre-registration the test results are the results for these comparisons.

**Mode (secondary):** the same 15 decisions as sampled on test (H4 at 5/54: −0.44 [−1.15, +0.18], no gain; F vs CEM at 4/48: −0.63 [−1.38, +0.11], no difference).

### B: radio analysis (confirmatory)
| rung | HR1 F − CEM, radio off [95%] | F seeds above CEM | HR1 decision | HR2 D [95%] | seeds D > 0 | HR2 decision |
|---|---|---|---|---|---|---|
| 4/48 | +0.35 [−0.59, +1.28] | 3/4 | no difference | +1.20 [+0.34, +2.07] | 4/4 | **depends on communication** |
| 5/54 | +1.12 [+0.30, +1.92] | 4/4 | **CEM faster** | +1.15 [+0.47, +1.83] | 4/4 | **depends on communication** |
| 6/60 | +0.99 [+0.27, +1.74] | 4/4 | **CEM faster** | +1.15 [+0.49, +1.85] | 4/4 | **depends on communication** |

- Bonferroni (6 decisions, descriptive): HR2 stays above 0 at every rung ([+0.04, +2.38], [+0.23, +2.02], [+0.26, +2.09]); HR1 at 5/54 touches 0 ([−0.01, +2.24]), at 6/60 just above ([+0.01, +1.96]).
- Mode: HR2 depends on communication at all three rungs; HR1 CEM faster at 6/60 only (5/54: +0.73 [−0.06, +1.52]).
- The decisions match the exploratory validation run at every rung (HR1: no difference / CEM faster / CEM faster; HR2: yes at all three).
- Descriptive, F − CEM per radio (sampled): with radio, F is ahead at 4/48 (reliable −1.37 [−2.28, −0.48]; other radio-on conditions −0.51 to −0.85, intervals touching 0) and level at 5/54 and 6/60 (−0.46 to +0.11, all intervals crossing 0); without radio, CEM is ahead at 5/54 and 6/60.

## Interpretation
- **Transfer holds on held-out missions.** Zero-shot and fine-tuned policies are 9.8–11.2 s faster than the best untuned heuristic at every rung, all seeds, both action rules. This is the strongest result of the scalable-team line.
- **Fine-tuning:** a gain is confirmed only at 6/60 m (−1.39 s). At 5/54 m the point estimate still favours F (−0.56 s, all 4 seeds) but the interval reaches +0.04, so the validation claim is withdrawn. Consistent with fine-tuning mattering more the further the rung is from the source; this trend is not tested.
- **Against vanilla MAPPO:** F's advantage (3.4–4.4 s) is confirmed at every rung, with the EXP-014 caveats (fixed budget, different reward and pre-training, B4 not converged).
- **Against the re-tuned CEM:** no difference is shown at any rung on test. The 4/48 m advantage on validation (−0.84) shrinks to −0.62 with an interval reaching +0.14, so "F beats CEM at 4/48" is withdrawn. Point estimates at 5/54 and 6/60 are now slightly positive (+0.20, +0.07). The defensible statement is "no difference shown at any rung; equivalence not tested" (intervals span about −1.4 to +0.85 s).
- **Communication (B):** HR2 is confirmed at all three rungs: removing the radio costs F about 1.2 s more than it costs CEM, relative to the radio-on conditions. Without radio CEM is faster at 5/54 and 6/60. So F's standing relative to CEM depends on communication, and CEM is faster when the radio is off at 5/54 and 6/60. Under Bonferroni, HR1 at 5/54 touches 0 ([−0.01, +2.24]) and is not reproduced by the mode rule, and HR2 at 4/48 has a lower bound of +0.04; the paper carries both caveats. HR2 does not show which messages matter, nor whether F uses messages better or relies on them more.
- **Caveats:** the Gate S label applies to every Z and F result. 21 decisions without correction; claims per rung. Test evaluated once per frozen method (D-033); the validation results were known when this record was written, but every rule was fixed at Gate T before any test evaluation.

## Decision
- **Paper claims (test split):** (1) zero-shot and fine-tuned transfer beats the best untuned heuristic at 4/48, 5/54, 6/60 m; (2) fine-tuning improves on zero-shot at 6/60 m (not shown at 4/48, 5/54); (3) F beats rung-trained vanilla MAPPO at every rung (fixed-budget comparison); (4) F vs the CEM-tuned Lookahead: no difference shown at any rung; (5) F's standing relative to CEM depends on communication at every rung, and without radio CEM is faster at 5/54 and 6/60 m.
- **Withdrawn validation claims:** H4 gain at 5/54 m (EXP-012), F better than CEM at 4/48 m (EXP-014). Their records point here.
- Owed (Gate T attempt 2 notes 1–2, tests only, after this experiment): end-to-end tests for the `--eval-commit` wiring (scripted and RL header commit, unknown commit), the split upper bound.
- Next: EXP-015 QA, then push and PR (D-032 E).

## QA
- **Attempt 1: PASS WITH NOTES** (docs/qa/QA-EXP015-2026-12-07.md): all 12 analyses reproduce; every header at E with a ledger-only `git_diff_sha256` (QA reconstruction per evaluation); ledger once per method; independent recomputation agrees; the 5/54 H4 withdrawal holds under 20 bootstrap seeds. Notes 1–6 applied (no "on par" wording, CRLF policy hash, ledger hash, runner wording, withdrawn claims in STATUS, Bonferroni caveats). Note 8: 4 seeds rather than the guide's 5, as in all earlier experiments. Note 9: Gate T notes 1–2 tests added after the experiment (tests only).
