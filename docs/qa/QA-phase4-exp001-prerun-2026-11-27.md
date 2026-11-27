# QA verdict: Phase 4 EXP-001 pre-run readiness - FAIL

Reviewer: independent QA. Branch `phase-4-baselines`, HEAD a9edb76 (code identical to 0ee197b; a9edb76 changes only docs/STATUS.md). I reviewed commits bb72283..HEAD (18 files, +2028/-60). This is a pre-launch gate: no full-budget result exists, so no claim is assessed.

**Short version.** The learning code, the B7 change (D-006), leakage, split hygiene, the statistics and the run/eval provenance are in good shape. The defects I found are in the Colab launch path, and two of them must be fixed before launch:
1. The GitHub token is written to disk. This breaks the stated "never stored" rule.
2. Nothing pins the code version across Colab sessions, so the 20 runs could silently be trained on different commits.

Both fixes are a few lines. No learning or evaluation logic needs to change.

## Gate criteria

Pre-run gate as the caller framed it, plus the parts of guide §7.3 and §9 that apply before results exist.

- [x] **Full test suite passes.** `.venv\Scripts\python.exe -m pytest -q`: 206 tests, 206 passed, 0 failed, 0 skipped (exit 0). The summary line is hidden because `addopts = "-q"` combined with `-q` gives `-qq`.
- [x] **Leakage: the actor sees nothing privileged.**
  - `actor_obs` (belief/render.py:35-51) uses only viewers 1..3 (the drones' own beliefs), `obs["pos"]`, `obs["own"]` and t. Neither the global belief nor the target is used.
  - `ActorPolicy` builds its own belief from `env.report`, the estimated drift and delivered records.
  - `test_evaluation_policy_ignores_privileged_state` perturbs `target0`, `drift` and the team scan map on every step and asserts bit-identical actions. It passes.
- [x] **Leakage: no critic sees the true target.**
  - `critic_obs` (render.py:54-65) contains the global belief, local beliefs, positions and time. It has no target channel.
  - `CentralCritic`, `CounterfactualQ` and `LocalCritic` take only `state` or `obs` (critics.py).
- [x] **Split hygiene.**
  - Training ids come from `sample_train_ids`, with `assert_train_ids` on every rollout (mappo.py:149-150).
  - No default path touches a test split: `rl_eval --split` is required, the queue hard-codes `validation`, and `compare` defaults to `validation`.
  - `--limit` is refused on test splits. The ledger refuses a second test use per key and records any override.
  - Mutants on all three ledger and limit rules are caught (see below).
- [x] **B4-B7 differ only in their defining change** (mappo.py:114-224, critics.py). All four share the actor, the rollout code, the optimizer, the setting-E hyperparameters (base.yaml) and joint gradient clipping (D-007). The only differences:
  - **B5:** a local critic on `obs`, with per-drone GAE on the shared reward.
  - **B6:** B4 plus `F` added to the reward only. `test_shaping_only_changes_the_reward` checks this.
  - **B7:** `CounterfactualQ` on (state, other drones' actions) and the D-006 advantage.
  - Value-loss normalization is the same per value sample for every method: `/total` for one value per mission, `/total*DRONES` for per-drone values.
  - Known side effect, disclosed in EXP-001: building the critic consumes torch RNG, so action-sampling streams differ between methods.
- [x] **D-006 is implemented as recorded.**
  - mappo.py:212-224 computes `ret` = λ-return with `Q(s, a_-i, a_i)` (the Q-value of the action taken) as the bootstrap, then `adv = ret - Σ_a π(a|o_i) Q(s, a_-i, a)`. Q is regressed on `ret`, the λ-return.
  - The baseline does not depend on the drone's own action at t, so the policy gradient stays unbiased.
  - Mutants that restore the old advantage, or replace π with a uniform policy in the baseline, are both caught by `test_coma_advantage_is_centred_under_the_policy`.
  - I reproduced the D-006 rationale myself (Re-checked numbers below).
- [x] **Statistics** (eval/bootstrap.py, eval/compare.py).
  - The claim rule is direction-aware: `Interval.improves(better)`, and `seeds_agreeing` counts only seeds on the improving side.
  - The two-level bootstrap is correct for this design. Assessment:
    - Resampling the seeds of different methods independently is right. Seeds are replicate training runs of each method. Sharing a seed number shares only the training-mission stream, so pairing the seeds would understate variance; independent resampling is the conservative choice.
    - Sharing one mission resample across both methods and all seeds is also right. Missions are a crossed factor: every policy plays the same 1000 missions under the same five traces.
    - Radios are averaged per mission first, so the mission is the cluster (guide §9.2).
    - The point estimate is the difference of grand means.
  - Mutants that flip the direction, ignore the sign in seed agreement, relax 4/5 to 3/5, drop seed resampling or unpair the missions are all caught.
- [x] **Gate 4 diagnostics** (compare.py:75-104) flag:
  - mean KL ≥ 0.03;
  - mean clip fraction outside 0.05-0.3;
  - explained variance not rising (last 10 vs first 10 updates);
  - entropy < 0.1 before 50% of the budget;
  - NaN;
  - budget not reached.

  Logs are de-duplicated by update. "Smooth entropy decay" is not automated and stays a QA judgement on the curves.
- [x] **Run provenance.**
  - Manifests record commit, dirty flag, diff hash, ENV_VERSION, versions, GPU name, argv and device. They are never overwritten.
  - `config.json` is written once, and a resume with any changed key except `device` is refused.
  - Log rows after the restored update are trimmed.
  - `final.pt` is used only when present; there is no fallback to `checkpoint.pt` (mutant caught).
  - `done.json` records the sha256 of `final.pt`.
  - Exact resume is bit-identical on CPU for all four methods (`test_resume_is_bit_identical_on_cpu`).
  - The queue's `queue_config.json` refuses mixing smoke and full settings in one root.
  - The ledger goes to `<root>/eval_ledger.jsonl` on Drive via `DRONE_EVAL_LEDGER`.
- [x] **Determinism.** I re-ran the smoke training of B7 seed 0 (same argv as `runs/smoke_e2e/b7/seed0/manifest_train.json`). The log rows are identical excluding timings, and the `final.pt` sha256 is identical (047c2ede...).
- [x] **GPU assertion and branch** (notebook 02, cell 4). The cell asserts a GPU unless `SMOKE`, clones or checks out `BRANCH = "phase-4-baselines"`, and prints the commit and branch.
- [ ] **Token never printed or persisted.** Printing is fine: every git output is scrubbed and `remote set-url` removes the token from `.git/config`. **Persisting fails:** see Blocking issue 1.
- [ ] **All 20 runs use the same code.** Not enforced: see Blocking issue 2.
- [x] **Experiment record.** EXP-001 has question, configuration, seeds, budget, evaluation rule, metrics, failure criteria and pre-run deviations (D-006, D-007). It was written before any run. Results, interpretation and decision are correctly left empty.

## Blocking issues (must fix before PASS)

1. **The GitHub token is persisted in `.git/logs` on the Colab VM** (notebook 02 cell 4, and the same pattern in notebook 01's setup cell from commit d55d37e).
   - `git pull --ff-only TOKEN_URL BRANCH` sets the reflog message to the full pull command line (builtin/pull.c `set_reflog_message`), so the URL with the token is written to `.git/logs/HEAD` and `.git/logs/refs/heads/<branch>`.
   - Reproduced with git 2.50 using a marker in the pull path. Afterwards `.git/logs/HEAD` contains `pull -q --ff-only ../SECRETTOKEN123/up main: Fast-forward`, and the marker also appears in `logs/refs/heads/main`.
   - The repository folder is on the VM's local disk, not Drive, so the exposure is limited. But the "token never stored" claim in the commit message and notebook text is false, and the folder can end up zipped or copied.
   - **Smallest fix:** in both notebooks, replace `git pull --ff-only TOKEN_URL BRANCH` with `git fetch TOKEN_URL BRANCH` followed by `git merge --ff-only FETCH_HEAD`. (`fetch` and `clone` anonymize credentials in FETCH_HEAD and the reflog; `pull` does not.) Then add an assertion at the end of the cell that `grep -rl <token> .git` finds nothing, so the claim is checked on Colab itself.
2. **Nothing pins the code version across Colab sessions.**
   - Each "Run all" pulls the latest `phase-4-baselines`, while the experiment will span several sessions (about 7 h of training on the free tier).
   - Any commit pushed mid-experiment would silently be used by later runs and by resumed runs. Neither `queue_config.json`, `check_or_write_config` nor `eval.compare` compares commits; the manifests record them but nothing reads them.
   - The implementation agent commits to this same branch (a9edb76 came after the smoke run), so this is likely, not hypothetical.
   - **Smallest fix (either is enough):**
     - (a) Tag the launch commit (for example `exp001-launch`) and have notebook 02 check out that tag, asserting `HEAD` equals it.
     - (b) In `run_queue.check_config`, store `git rev-parse HEAD` in `queue_config.json` on first use and refuse a later call from a different commit or a dirty tree.

     (b) is preferred because it also protects local runs. In both cases, have `eval.compare` list the distinct `git_commit` values from the train and eval manifests in `summary.json`, and refuse if there is more than one.

## Non-blocking notes

Grouped by area.

### Robustness and pipeline

1. **Make checkpoint writes atomic (recommended before launch).**
   - `Trainer.save` writes straight to `checkpoint.pt` and `final.pt` on Drive. A disconnect during the write leaves a truncated file.
   - A truncated `checkpoint.pt` makes every later resume fail, so the run cannot finish without manual deletion.
   - A truncated `final.pt` is worse. The rerun loads the good `checkpoint.pt`, sees `final.pt` exists, skips rewriting it, and writes `done.json` with the hash of the broken file. Evaluation then fails loudly, but the run is marked done.
   - Fix: `torch.save` to `path.with_suffix(".tmp")`, then `os.replace`. Likewise for `done.json`.
2. **The scripted step is skipped if any one scripted result exists** (run_queue.py:126). If the session dies after, say, B1 and B2 are written, B3 is never produced, and `compare` refuses with a missing-file error on every later call. Skip only when all `DEFAULT` policies' JSON files exist, or skip per policy.
   - Cost check: the scripted references took 48 s for 50 missions on this laptop's CPU, so about 16 min for 1000. They will not stall the queue.

### Sampled evaluation and comparability

3. **Sampled evaluation depends on the batch partition and the device** (the known open issue).
   - Judgement: **acceptable for EXP-001, not blocking.**
   - Every learned method is evaluated through the same queue with `--batch 100` and `--device cuda`, and every `ActorPolicy` uses generator seed 0. Methods therefore get common random numbers, which is fair and reduces the variance of paired differences.
   - Two consequences to record in EXP-001:
     - (a) Sampled numbers are reproducible only with the same batch size and device type (CPU and CUDA multinomial differ). The header records both.
     - (b) Because each batch of 100 starts the same stream, mission j of every batch, and of every radio replay, gets the same uniforms. This adds a small correlation between missions in the sampling noise, which the mission-cluster bootstrap assumes away. The effect should be small; a longer-term fix is to seed per mission id.
   - Also add `"batch"` and `"device"` to `RL_MATCH` in compare.py, so a mixed CPU/GPU or mixed-batch table is refused rather than only noted.
4. **`compare` does not check that the training configs agree.** It checks method and seed, and `budget not reached` is judged against each run's own `config.json`. A run trained under another lr or budget in the same root is prevented only by the resume guard and `queue_config.json`. Suggest comparing `config_hash` modulo `method` and `seed` across runs, or at least listing the distinct hashes.

### Statistics

5. **The bootstrap is slightly narrow in the seed dimension.**
   - The percentile bootstrap with 5 seeds understates the between-seed variance by a factor of (n-1)/n = 0.8, about 11% too narrow in SD.
   - The 4-of-5 seed rule offsets this partly. Consider also reporting a seed-level t-interval, or state the caveat in the results.
6. **`compare` prints a "gain claim" column for detection,** which EXP-001 lists as secondary ("never claim on secondary metrics alone"). Label that row "secondary", or base the claim column on `capped_s` only.

### Reporting gaps

7. **No mode-action table is produced.** The queue runs `compare` only with `--actions sampled`, although EXP-001 reports mode as secondary. Add a second `compare` call with `--actions mode --out <root>/compare_mode`.
8. **Two compare mutants survived the suite:**
   - removing the mission-id/radio equality check in `check_same`;
   - setting detection's direction to `"lower"`.

   A third mutant also survived `tests/test_mappo.py`: feeding the B4/B6 critic a zeroed state inside `targets()` only.

   The code is correct as written, but the tests would not catch a regression. Add:
   - one test that changes `ids` in one npz;
   - one that asserts `differences[...]["detection"]["better"] == "higher"`;
   - one that asserts the B4 value used in `targets()` changes when `r.state` changes.

### Reproducibility and protocol

9. **GPU training is not bit-reproducible.** `scatter_add_` and the cuDNN convolution backward are non-deterministic, and `torch.backends.cudnn.deterministic` is not set. A run resumed on Colab therefore continues a valid but non-identical trajectory. The CPU bit-exact resume test does not cover GPU. State this in EXP-001 (it applies equally to all methods).
10. **There are two ledgers:** the repo's `results/eval_ledger.jsonl`, and Drive's `<root>/eval_ledger.jsonl` under the queue. The test-once rule only holds within one ledger. Not an issue for EXP-001 (validation only), but before any test split is used, name one canonical ledger, or have `ledger.check` read both.
11. **Learning curves.** Notebook 02 plots training-rollout statistics and is correctly captioned "NOT evaluation". The audit (§6.4) says reported learning curves should come from periodic validation evaluation of the snapshots (now saved every 10 updates). Plan that evaluation before the Gate 4 write-up.
12. **Missing-token error message.** If the `GITHUB_TOKEN` secret is missing, `userdata.get` raises its own error, but a `None` token would reach `.replace(TOKEN, "***")` and give a confusing `TypeError`. Assert that the token is a non-empty string first.
13. **01 walkthrough:** a failed `git pull` only prints "git pull skipped" and continues on stale code. That is acceptable for a walkthrough, and blocking issue 1 applies to it too.

## Re-checked numbers

| Check | Reported | Reproduced |
|---|---|---|
| Smoke B7 seed 0, update-1 approx-KL (`runs/smoke_e2e/b7/seed0/log.jsonl`) | 0.006900382144930134 | 0.006900382144930134 (all 3 log rows identical excluding timings; final.pt sha256 identical, 047c2ede...) |
| D-006, B7 update-1 KL under setting E | 0.004-0.007 (32 missions); original design 0.10-0.25 | 32 missions, CPU, seeds 0 and 1, one update. B7 D-006: KL 0.0034 / 0.0064 (clip frac 0.022 / 0.079). B7 original advantage: KL 0.330 / 0.360 (clip frac 0.68 / 0.71). B4 on the same footing: KL 0.0045 / 0.0052. D-006 is confirmed, and the original design was even less stable than recorded. |
| Full test suite | all pass | 206 / 206 pass |
| Scripted references, 50 validation missions x 5 radios (not a result, development numbers) | n/a | Capped time, seconds: B1 30.99, B2 20.60, B2-radio 20.72, B3 transit 14.38, lookahead 15.48, miss-likelihood 17.37. Consistent in order and magnitude with earlier phases. |

**Mutation spot-checks** were run on a scratch copy (`git archive HEAD`); the repo was not modified. 17 mutants: 14 caught, 3 survived.
- **Caught:**
  - direction flip in `improves`;
  - `seeds_agreeing` ignoring the sign;
  - 3/5 instead of 4/5;
  - no seed resampling;
  - unpaired missions;
  - ledger test-reuse;
  - ledger partial test split;
  - `checkpoint.pt` fallback;
  - Gate 4 KL check removed;
  - B7 original advantage;
  - B7 uniform baseline;
  - resume guard disabled;
  - numpy RNG not restored on resume;
  - log not trimmed on resume.
- **Survived:**
  - compare without the mission-id check, and detection direction flipped (note 8);
  - B4 critic fed a zeroed state inside `targets()` only (note 8).

## Claims assessment

- No result claims exist yet. The pre-registered claim rule is implemented correctly: a 95% two-level interval on the improving side, plus at least 4 of 5 seeds agreeing in that direction.
- "B7 under D-006 is stable at update 1 (KL ≈ B4)" -> **supported** by QA's re-run (two seeds, one update; not evidence about the full run).
- "Exact resume is bit-identical" -> **supported on CPU**. **Not applicable on GPU** (note 9).
- "Token never printed or stored" -> **not supported**: never printed, but stored in the reflog (blocking issue 1).

## Next allowed step

- Fix blocking issues 1 and 2 (notebook 02 and 01 setup cells, `run_queue.check_config` and/or a launch tag, and a commit check in `eval.compare`), with a test for the commit guard. Then re-submit for a short re-review limited to those changes.
- Notes 1 and 2 (atomic writes, scripted skip) are strongly recommended in the same commit, because both can strand a Colab run.
- Notes 3(a)/(b) and 9 should be added to EXP-001's "Notes known before running".
- No EXP-001 run may be launched until the re-review passes. Nothing in B4-B7 learning, leakage, splits or statistics needs to change.
