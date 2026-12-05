# QA verdict: Gate S0 (scalable-teams infrastructure, branch feat/scalable-teams, 61c188d + a57a6cf) - FAIL

Reviewer: independent QA, 2026-12-05. Base: e89ba02 (untouched checkout in the session scratchpad). Python: `.venv` (Python 3.12.4, torch 2.5.1+cu118, NumPy 1.26.3, SciPy 1.13.1). No source, test, config or experiment file was edited. All mutation testing was done in a `git archive a57a6cf` copy outside the repo.

FAIL count for Gate S0: 1 of 3. The code for the original 3-drone task is unchanged; I checked this more widely than the implementer did. Three small things block, all on the EXP-011 path: a provenance check that never runs in the real layout, a belief path with no test that EXP-011's transfer evaluation uses, and decision-rule tests that cannot fail. A fourth item is the red test suite. It is not caused by S0, but QA cannot approve over it on its own authority.

## Gate criteria (docs/SCALABLE_TEAMS_PLAN.md "Rules" and "Design", D-021 to D-024)
- [x] **G-1. With `drones=3` and the new flags off, every earlier path is bit-identical to e89ba02.**
  - I re-ran `experiments/s0_equivalence.py` myself at e89ba02 and at a57a6cf on this machine. Result: 46 identical, 0 different. My base and head files also match the committed `results/s0/equivalence_base_e89ba02.json` and `equivalence_head.json` exactly (46/46 each).
  - I also wrote my own differential script (scratchpad `qa_diff.py`) for paths the script does not cover. It also gave 87 identical, 0 different. Covered paths:
    - radio traces for all 5 kinds and scenarios for all 8 difficulties, on 300 validation seeds;
    - full rollouts on every difficulty (standard, hard, private, 5 mismatch variants), each with `event_radio` on and off and with training mode (`terminate_on_detection=False`) on and off. At every step I hashed obs, info (including `Delivered` and `DeliveredReports`), the actor and critic tensors, `report_view` and `forecast_view` (received and not), q_t and the particle state. I forced resampling with `ess_fraction=0.9`, giving 46 to 67 resample events per run;
    - 25 PyBullet steps;
    - extra training runs: G1-T private and hard, G2 hard, B5 private, B7 private, B6 hard;
    - actor evaluation with mode and sampled actions on private, hard and `mm_drift2`.
  - GPU (local RTX 3050 Ti): actor evaluation with sampled and mode actions is identical at base and head. GPU *training* differs from run to run even at head (head vs head again: 4 of 4 training hashes differ). This is pre-existing CUDA nondeterminism, so GPU training cannot be compared bit for bit. By reading the diff, the n = 3 tensor operations are unchanged.
  - `env_pz` is not changed by the diff and still builds a 3-drone `VecSearch` with the default.
- [ ] **G-2. Full test suite passes.** I ran `pytest -p no:cacheprovider` at both commits:
  - head: 357 pass, 6 fail (363 tests = 324 + 39 new);
  - base e89ba02: 318 pass, 6 fail (324).
  - The same 6 tests fail at both commits, and the computed fingerprints in their failure messages are identical at base and head (weights `2cf7852d…`, `5c149cda…`, `51bec04b…`, `9d95333d…`, beliefs `5d975c55…`). So S0 does not cause them, but the suite is red. See blocking issue 4.
- [x] **G-3. Nested team sizes; each link loses exactly 25 slots.**
  - I checked `radio_trace` for n = 1 to 8 on 200 seeds × 5 kinds: shape (100, n(n−1)), exactly 25 blocked slots per lossy link, 0 for reliable, 100 for off.
  - Links among drones 0–2 reuse the base columns. Detector and private-report columns are nested (tests pass, and mutants M01, M02 and M20 are caught).
  - The extra streams (701 with (a, b); 702 with key 1; 703) do not collide with any existing `SeedSequence` key. I grepped every key: 31, 701, 702, 703, 905, 906.
- [x] **G-4. Size-free networks behind flags; refusals.**
  - `Config` refuses `drones != 3` unless both flags are on (M18 caught), refuses the flags off the mappo path, and refuses pooled critic + G2.
  - `IdFreeActor` is equivariant to drone order, and each drone's output depends only on its own observation (tested).
  - Because G2 is refused at n ≠ 3, the G2 loop over drones at n ≠ 3 can never run (M22 is an equivalent mutant).
- [x] **G-5. Evaluation and compare plumbing.**
  - `rl_eval --drones` refuses ID actors at other sizes (M12 caught). `scripted_eval --drones` refuses the B3 policies at other sizes.
  - Ledger and headers record `drones`. `compare` treats a missing value as 3 and refuses mixing sizes (M13 caught). The summary drops `drones` when it is 3.
  - **Gate 1 feasibility against the a44b784 parent runs.** I simulated it with real configs: the base `load_config('configs/g1t_time_aligned.yaml')` against the head `load_config('configs/g1t_noid.yaml')`.
    - The only key the new config adds is `drones` (in `LATER_FIELDS` as 3). `flags` may differ, and the new flag keys are absent in old configs.
    - `LABEL_FLAGS` and `LABEL_SETTINGS` pass for both labels, and `check_same` passes between an old header without `drones` and a new one with `drones: 3, train_drones: 3`.
    - Conclusion: `eval.compare --methods g1t g1t_noid --baseline g1t --parent-commit a44b784 b3bd823` can run. EXP-008's setting (validation, cuda, batch 100) matches the EXP-011 plan.
- [ ] **G-6. EXP-011 pipeline is safe to launch.** Blocked by issues 1 and 3 below.
- [x] **G-7. Leakage at other team sizes (claim 6, plus my own check with the radio on).**
  - The suite's 5-drone test covers the radio-off case only.
  - My own check (scratchpad `qa_leak.py`) covers n ∈ {2, 5, 6} × {standard, private} × {scattered, burst25, reliable}, with real deliveries (for example n = 6, scattered: 805,920 records sent, 605,788 received). At t = 10, 50 and 100, every drone's local belief equals an oracle belief built only from that drone's own scans plus the records (and reports) delivered *to it*.
  - Setting the true target and drift to 0 and `env.team` to all-true leaves the actor observation byte-identical.
  - A leak mutant in `actor_obs` (local = `g[:, :-1]`, so drone 0 would see the global belief) is caught by `tests/test_belief.py` (3 tests) and `test_belief_reference.py`.
  - Conclusion: no leak at other team sizes.
- [x] **G-8. Trainer per-drone normalisations for n ≠ 3.**
  - The PPO terms are `Σ_drones,steps / (total · nd)`, KL, clip fraction and entropy are divided by `total · nd`, and `weighted_terms` uses `surr.shape[1]`. All of these are means over drones and steps, so for n = 3 they equal the old `DRONES` normaliser.
  - The shared-actor gradient stays an average over drones, so its scale does not grow with n. This suits mixed-size training (EXP-012), and the diagnostics stay comparable with the Gate 4 bands.
  - The value loss is per mission and unchanged. GAE at n ≠ 3 expands to `nd`.
  - The code is correct by inspection but untested (see notes).
- [x] **G-9. Research hygiene.** EXP-011 is written before any run, with parent, seeds, budget and pre-registered rules. The flag is the one change. D-021 to D-024 are recorded.

## Blocking issues (must fix before PASS)
1. **The checkpoint-provenance check in `experiments/exp011_transfer.py` never runs in the real layout.**
   - `cloud/modal_runs.py::eval_transfer` copies only `config.json`, `manifest_train.json`, `log.jsonl` and `final.pt` into `<exp>/n<k>/<method>/seed<s>`. It does **not** copy `done.json`.
   - `load_size` checks the hash only `if (d / "done.json").exists()`, so it silently skips the check that EXP-011 lists under "What would count against the setup".
   - `test_exp011_transfer_rule` passes only because it writes `done.json` by hand.
   - **Smallest fix:**
     - add `"done.json"` to the copied files in `eval_transfer`;
     - in `load_size`, refuse when `done.json` is missing;
     - add a test case: missing `done.json` → `SystemExit`.
2. **The belief update at n ≠ 3 with the radio on has no test, and EXP-011's transfer evaluation uses it.**
   - Mutant M06 changes the de-duplication key in `ParticleBelief.apply_records` from `k = self.drones` to `k = DRONES`. That causes key collisions at n ≥ 4, so delivered records are silently dropped.
   - M06 passes the whole of `tests/test_scalable_teams.py`. My oracle check catches it (`AssertionError: (5, 'standard', 'scattered', 10, 0)`).
   - The only S0 belief test at another size uses radio `off`, so no record is ever delivered.
   - **Smallest fix:** add a test with n = 5, a lossy radio and about 30 steps, asserting that viewer 1 + i equals a belief updated only with drone i's own scans plus the records with `dst == i`. The logic of scratchpad `qa_leak.py` is enough.
3. **The tests of the pre-registered H2 rule cannot fail on the rule's two conditions.**
   - Mutants M15 (`seeds_better >= 3` instead of `== 4`) and M16 (`diff < 0` instead of `high < 0`) both survive.
   - The test data (offsets −3 s and +1 s) satisfy or violate both conditions at once.
   - **Smallest fix:** in `test_exp011_transfer_rule`, add one case where the mean is below 0 but the interval crosses 0 (expect "no"), and one where the interval is below 0 but one seed is worse than B2r (expect "no").
4. **The suite is red. S0 does not cause this, but QA cannot approve over it alone.**
   - The 6 golden tests (b3bd823, a44b784, 158a0e3, G2 flag-off, 2 × private) fail at the untouched e89ba02 with the same computed values as at head.
   - They **passed on this machine's `.venv` the day before** (docs/qa/QA-EXP009-EXP010-2026-12-04.md: 324/324 at 3971b1b). Between 3971b1b and e89ba02 only `presentation/` code changed, and the package versions match the lock file. So this is environment drift with an unknown cause, not a property of the code.
   - Turning MKL instruction sets (AVX2, AVX512), `MKL_CBWR=COMPATIBLE` or `OMP_NUM_THREADS=1` on did not restore the goldens.
   - It is also not only training losses: `test_standard_and_hard_scripted_outcomes_and_beliefs_match_commit_fff77cd` fails on `standard/belief` and `hard/belief` hashes too (particle-filter floats), while the scripted outcomes match.
   - **Smallest fix (either one):**
     - (a) run the 6 golden tests at a57a6cf in another recorded environment where they pass (for example the Modal CPU image, a few cents) and record the environment; or
     - (b) the user explicitly accepts the 6 failures as pre-existing environment drift, recorded in docs/DECISIONS.md.
   - Either way, record the same-machine argument in DECISIONS: branch ≡ e89ba02, shown by s0_equivalence (46/46) and QA's own 87/87; and e89ba02 ≡ a44b784, shown by the 2026-12-04 green suite with no code change since. `compare --parent-commit a44b784` will rely on this argument for EXP-011 Gate 1.
   - Correct the wording "training losses differ; rollouts identical" to include the belief hashes.

## Non-blocking notes
- **Start positions are not nested; the docstrings say they are.**
  - The `sim/team.py` module docstring says "drone i gets the same start". The starts actually depend on n: drone 0 is at x = 12 for n = 3, 7.5 for n = 4 and 3 for n = 5. The test docstring itself says so.
  - EXP-011's "same start rule" is technically true but misleading.
  - Missions are paired across sizes by target, drift, report and radio trace, not by drone trajectories. Fix the docstring and the plan wording.
- **Mutants that survive on paths EXP-011 does not use. Add tests before the experiment that uses each path:**
  - M03, M04 and M05 (PPO, weighted-term and KL normalisers using 3): before EXP-012, for example by checking that the losses and diagnostics of an n-drone rollout equal a hand-computed mean over drones;
  - M07 (report rows using `VIEWERS`) and M08 (the extra drones' private reports reuse drone 0's stream, so drone 3's report equals drone 0's): before any run of the private variant at n ≠ 3;
  - M17 (pooled mean replaced by sum): before EXP-012.
- **Mutation score:** 23 hand mutants against `tests/test_scalable_teams.py`.
  - Caught (11): M01, M02, M09, M10, M12, M13, M14, M18, M19, M20, M21.
  - M11 (actor-obs leak) is caught by the older belief tests.
  - Equivalent (1): M22.
  - Surviving (10): M03 to M08, M15 to M17, and M23 (deleting the `done.json` check survives because of issue 1). Of these, M06, M15, M16 and M23 are on the EXP-011 path (blocking issues 1 to 3); the rest are listed above.
- **EXP-011, Gate 1 margin.**
  - The +0.5 s margin is about G1-T's whole gain over G1 (0.48 s). So "non-inferior" cannot tell `g1t_noid` apart from G1.
  - With 4 seeds per arm (G1-T seed SD 0.23 s), a tighter margin would be underpowered, so the choice is defensible.
  - The record should say so, and also report `g1t_noid − g1` (descriptive) so readers can see whether the G1-T gain is kept.
- **EXP-011, H2 reference.**
  - B2r is a low bar: 21.81 s vs G1-T's 12.56 s at n = 3.
  - On 200 validation missions, B2r is the best scripted reference at n = 2 and n = 4, essentially tied with Sweep at n = 5 (18.33 vs 18.38 s), and *beaten by B2 at n = 6* (15.85 vs 15.90 s).
  - Suggestion before launch: use the best of B1, B2 and B2r at each n (or all three) as the rule reference. Word a "transfers" result as "beats the size-generic scripted references", not as general competence.
  - The H2 bootstrap treats the 4-seed mean as fixed. The 4/4-seed condition makes up for that. The conjunction across the four sizes is an intersection-union rule, so no multiplicity correction is needed.
- **Budget is reasonable.**
  - Recent cost per run was about $0.33 (EXP-009) to $0.6 (EXP-010), so 4 runs cost about $1.3–2.4.
  - The 32 transfer evaluations are heavier at n = 6: 7 belief viewers instead of 4, roughly 1.75× per mission.
  - $3–4 is plausible, and $5 is a safe upper bound, within the $30 (D-024).
- **Ledger test-split key.** The test-split refusal key (checkpoint sha, or scripted policy and code hash) ignores `drones`. A later test-split evaluation at a second team size would be refused, or would need `--i-know-this-reuses-test`. Decide this before any test-split use (none is planned).
- `eval_transfer` does not re-check the copied `final.pt` against the source run. Issue 1's fix covers it once `done.json` is copied with it.
- `Sweep` now builds float routes instead of int routes. The values are equal (tested), and the outcomes are identical (equivalence).
- Two process notes:
  - My first differential run reported 29 false differences. My own hash had serialised the `Delivered` dataclass as an object array. After the fix the result is 87/87. I mention it so nobody reuses that hashing pattern.
  - The caller told me not to edit any file other than this report, so I did **not** update the QA column of docs/STATUS.md. The implementation agent should set it to "FAIL (docs/qa/QA-S0-scalable-teams-2026-12-05.md)".

## Re-checked numbers
| Item | Reported | Reproduced by QA |
|---|---|---|
| s0_equivalence base vs head | 46/46 identical | 46/46 identical; my files also match the committed JSONs exactly |
| Full suite, head | 39 S0 tests pass; same 6 golden failures as base | 357 pass, 6 fail; base 318 pass, 6 fail; same 6 tests, same computed values |
| B1 Sweep, n = 3, full validation (1000 × 5) | 27.593 s, detection 0.811 (EXP-008 table, b3bd823) | 27.593 s, 0.811 (branch code) |
| B2r, n = 3, full validation | 21.814 s, 0.772 | 21.814 s, 0.772 |
| Scripted at other sizes (200 missions; descriptive, not claimed) | — | n = 2: B1 35.01 / B2 28.01 / B2r 27.69; n = 4: 24.00 / 20.03 / 19.64; n = 5: 18.38 / 18.85 / 18.33; n = 6: 16.56 / 15.85 / 15.90 s |

## Claims assessment
1. Default team size unchanged with the flags off → **supported**: 46/46 re-run, plus 87/87 extra fingerprints, plus GPU evaluation identical.
2. The 6 golden failures are pre-existing → **supported** (identical at base, same values). "Machine-dependent" is **not accurate**: they passed on this machine one day earlier, so this is environment drift with an unknown cause. The belief hashes also differ. The same-machine equivalence is an adequate substitute *for the claim that S0 changes nothing*, but not for a green suite (issue 4).
3. Nesting and loss rule → **supported** for detectors, reports and radio. "Drone i keeps start rule" is supported only in the literal sense; positions differ (note).
4. Flags and refusals → **supported**.
5. Evaluation, compare and Modal → **mostly supported**: compare can run EXP-011 Gate 1 against a44b784 runs, and old tables are unchanged. `eval_transfer` plus `exp011_transfer` provenance is **not supported** (issue 1). H2 is correct in code, but its tests do not discriminate (issue 3).
6. Leakage at other sizes → **supported**, including with the radio on (QA check), but the suite tests the radio-off case only (issue 2).

## Next allowed step
- Fix blocking issues 1 to 3: two lines in `cloud/modal_runs.py` and `experiments/exp011_transfer.py`, plus three small tests.
- Resolve issue 4 by (a) running the goldens in another environment where they pass, or (b) getting the user's explicit acceptance, recorded in DECISIONS.
- Then re-submit Gate S0 (attempt 2 of 3).
- **No EXP-011 run, pilot included, may start** before Gate S0 passes.
- Optional but advised while EXP-011 is still unrun: settle the H2 reference and the Gate 1 reporting notes above.
