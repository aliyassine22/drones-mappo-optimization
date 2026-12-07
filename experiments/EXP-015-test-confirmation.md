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

## Results / Interpretation / Decision / QA
(not yet run)
