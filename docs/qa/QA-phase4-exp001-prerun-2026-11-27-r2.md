# QA verdict: Phase 4 EXP-001 pre-run readiness (re-review, attempt 2) - PASS WITH NOTES

Reviewer: independent QA. Branch `phase-4-baselines`, HEAD f4bf5c9. This re-review covers only the fixes for the previous FAIL (docs/qa/QA-phase4-exp001-prerun-2026-11-27.md):
- dc4177c: EXP-001 caveats
- d53902e: token through environment git config only
- 3b11ef0: commit pin, compare refusals, per-policy scripted skip
- b5b9b37: atomic writes
- f4bf5c9: B4/B6 critic-state test

Learning code, leakage, splits and statistics were not re-reviewed. They passed in the previous report and the fix commits leave them unchanged, apart from `Trainer.save` now calling `atomic_save`.

**Short version.** Both blocking issues are fixed correctly:
- the token can no longer reach `.git`, and this is checked on Colab itself;
- one code commit is now pinned per results root.

All five recommendations were implemented, and every guard I mutated was caught by a test. What remains is notes, the main one being that GitHub authentication cannot be verified without a real token; the Colab smoke run checks it.

## Gate criteria (limited to the previous FAIL)

- [x] **Full test suite passes.**
  - `.venv\Scripts\python.exe -m pytest -o addopts="" -q`: 240 passed, 0 failed (12 min 20 s).
  - The five targeted files (`test_colab_git`, `test_run_queue`, `test_eval_integrity`, `test_atomic`, `test_mappo`): 92 passed.

- [x] **Blocker 1: the token is never in a URL, argv or `.git`** (experiments/colab_git.py, notebook 02 cell 4, notebook 01 cell 3).
  - The token reaches git only through `GIT_CONFIG_COUNT/KEY_n/VALUE_n`, as `http.https://github.com/.extraheader = AUTHORIZATION: basic base64(x-access-token:TOKEN)`. These variables go in a per-call copy of the environment; `os.environ` is not changed, so training subprocesses never see the token.
  - Clone, fetch, checkout and merge use the clean URL, and `git pull` is gone from both notebooks (a test enforces this).
  - After every git call, `.git` is scanned for both the raw token and its base64 form. Notebook 02 also re-scans explicitly.
  - All git output is scrubbed of both forms, including the error path.
  - A missing or empty secret now raises a clear error (old note 12).
  - The helper block in both notebooks is byte-identical to the tested module (a test checks this).
- [x] **Other places the token could persist.** I checked each one:
  - **FETCH_HEAD, reflogs, `.git/config`, packed-refs:** these hold only the clean URL. The test with a real local remote scans every file under `.git` after a clone and a fast-forward.
  - **Credential helpers:** not involved. The token never goes through `credential fill`, so `credential approve` (the step that stores credentials) never runs. With `GIT_TERMINAL_PROMPT=0`, a bad token fails instead of prompting.
  - **Shell history:** none. git is called with an argument list and no shell.
  - **Trace output:** git redacts `Authorization` headers in `GIT_TRACE_CURL` by default.
  - **Notebook outputs:** only scrubbed text is printed. The stored outputs of notebook 02 are empty. Notebook 01 cell 3 has one stale output from the old code, which contains no token (note 3).
  - **Process environment (`/proc/<pid>/environ`):** the token is there only while the git process runs.
  - **Kernel memory:** the token stays in the `TOKEN` / `_tok` variable (note 4).
- [x] **The extraheader approach authenticates against GitHub.** Verified as far as possible without a real token:
  - `git config --get-urlmatch http.extraheader https://github.com/aliyassine22/drones-mappo-optimization.git` with the same environment variables returns the header.
  - For another host it returns nothing (exit code 1), so the header is scoped to github.com.
  - This is the same key and header format that `actions/checkout` uses for private repositories, with `x-access-token` as the user name and the token as the password.
  - Environment config needs git 2.31 or later; Colab's Ubuntu 22.04 ships 2.34.
  - The header is sent on every request, including the first, so no 401 round-trip is needed.
  - Not verified live (note 1). A failure would be a loud `git clone failed` error, not a silent fallback.
- [x] **Blocker 2: code pinning.**
  - **Pinning:** the first `run_queue` call on a root writes `commit: <HEAD>` into `queue_config.json`, and only from a clean tracked tree. Untracked files such as `drone_search.egg-info` do not count as dirty.
  - **Enforcement:** later calls from another commit, or with tracked changes, are refused with a clear message. A root created before this change, without a commit, is pinned on its next use.
  - **Notebook 02:** reads the pin from Drive before syncing the code. It checks out that commit as a detached HEAD, or the branch tip on first launch, and prints which case applied. The queue guard then re-checks the commit (defence in depth).
  - **Status:** `--status` shows the pinned commit. On `runs/smoke_pin` it reports "pinned commit: f4bf5c9b... (code is at this commit)".
- [x] **`compare` refuses mixed code or settings** (eval/compare.py).
  - It refuses:
    - more than one distinct commit across every train manifest of every run (resumes included), every eval header and every scripted header;
    - any missing commit;
    - a mismatch in `batch` or `device` (added to `RL_MATCH`);
    - training configs that differ in a key outside `ALLOWED_CONFIG_DIFFERENCES`.
  - The commits are listed in `summary.json` and `table.md`.
  - Checked on real artifacts: on a scratch copy of `runs/smoke_pin` with one train manifest's commit changed, `compare` exits with code 2 and lists both commits.
- [x] **`ALLOWED_CONFIG_DIFFERENCES = ("method", "seed", "device")` is right.**
  - The full key set of `config.json` (runs/smoke_pin/b4/seed0/config.json) is: method, seed, missions, budget, gamma, lam, clip, epochs, minibatches, lr, entropy_start, entropy_end, value_coef, max_grad_norm, particles, shaping_coef, shaping_mask_terminal, radios, difficulty, device, chunk, log_every, flags.
  - `configs/b4..b7*.yaml` each set only `method`, and `seed` is the replicate.
  - `device` is already ignored by the resume guard and is recorded in the manifests.
  - Every other key must be identical for a fair comparison. That includes `shaping_coef` and `shaping_mask_terminal`, which only B6 reads, so the commit's reasoning is correct.
  - Mutants that allow `lr` or `shaping_coef` to differ are both caught.
- [x] **Atomic writes.**
  - `algos/atomic.py` writes to `<name>.tmp`, then flushes, fsyncs and `os.replace`s it onto the target. The temp file is removed on any exception.
  - Used for `Trainer.save` (`checkpoint.pt` and `final.pt`), snapshots, `config.json` and `done.json`.
  - The previous failure mode, where a truncated `final.pt` got its hash recorded in `done.json`, can no longer occur.
- [x] **Per-policy scripted skip.** Only the policies whose `eval_validation_<p>.json` is missing are re-run (`--policies *missing`).
- [x] **The three surviving mutants now have tests:** compare's mission-id check, detection direction `higher`, and the B4/B6 critic state in `targets()`.
- [x] **EXP-001 caveats added:**
  - sampled-evaluation batch and device dependence, and the per-batch stream correlation;
  - GPU training is not bit-reproducible;
  - the bootstrap is about 11% narrow in the seed dimension;
  - detection is descriptive only.

## Blocking issues (must fix before PASS)

None.

## Non-blocking notes

1. **Live GitHub authentication is not verified by QA,** because no token was available. Run notebook 02 with `SMOKE = True` on Colab before the real launch. It exercises clone, fetch, the detached checkout on its second "Run all", and the on-Colab `.git` scan.
2. **Rotate the GitHub token if the old notebook cells were ever run on Colab.** The old cells used `git pull` with a token URL. Those VMs are ephemeral, but the token was on disk there and may have been copied.
3. **Notebook 01 cell 3 keeps a stale output** from the old code (`$ git -C ... remote set-url ...`). It contains no token but does not match the current cell. Clear outputs before committing notebooks.
4. **Kernel hardening (optional).**
   - Add `del TOKEN` (notebook 02) and `del _tok` (notebook 01) after `sync_code`.
   - Do not switch IPython to `%xmode Verbose`, which prints local variables in tracebacks.
5. **`compare` ignores `git_dirty`.** The queue's guard covers the queue path. A manual `algos.train` from a dirty tree at the pinned commit would still pass `compare`.
   - Smallest fix: in `check_commits`' sources, treat a manifest with `git_dirty: true` as unverifiable.
6. **The smoke root and the full root are pinned independently.**
   - The full root pins whatever the branch tip is at its first launch, which can differ from the commit the Colab smoke run tested.
   - Before the full launch, check that the commit printed by cell 4 equals the `commit` in `<DRIVE_ROOT>_smoke/queue_config.json`, or push nothing between the two.
7. **Notes carried over from the first report, still open and not blocking for launch:**
   - (6) Label the detection claim column as secondary in `table.md`. EXP-001 now says it is descriptive.
   - (7) The queue still runs no mode-action `compare`.
   - (10) There are two ledgers: the repo's `results/eval_ledger.jsonl` and the per-root one on Drive.
   - (11) Learning curves from snapshot validation evaluation are still to plan before the Gate 4 write-up.

## Re-checked numbers

| Check | Reported | Reproduced |
|---|---|---|
| Full test suite | all pass | 240 / 240 pass |
| `runs/smoke_pin` compare (b4 seed 0, 2 missions x 5 radios) | summary.json | Re-ran `eval.compare` into the scratchpad. Every key of `summary.json` is identical except `provenance` (timestamps): b4 capped 50.0 s, detection 0.0, coverage 18.4, `git_commits` = [f4bf5c9b...]. |
| `runs/smoke_pin` provenance | one commit | All 10 manifests (train, 2 evals, compare, 6 scripted): `git_commit` f4bf5c9b..., `git_dirty` false. `queue_config.json` pins the same commit. |
| Mixed-commit refusal on real artifacts | refused | Exit code 2: "runs and evaluations were produced by different git commits". |

**Mutation spot-checks.** Run on a scratch copy built with `git archive HEAD`; the repo was not modified. All 20 mutants were caught.
- **run_queue (4):** ignore the pin mismatch; disable the dirty guard; count untracked files as dirty; restore the any-file scripted skip.
- **compare (9):** allow two commits; drop `batch` from `RL_MATCH`; allow `lr` to differ; allow `shaping_coef` to differ; ignore train-manifest commits; ignore the eval-header commit; ignore scripted commits; accept a missing commit; remove the mission-id check.
- **Previously surviving (2):** detection direction set to `lower`; B4 critic fed a zeroed state in `targets()`.
- **Atomic writes (1):** write straight to the target, not to `.tmp`.
- **colab_git (4):** no scan inside `git()`; no scrubbing; no base64 scan; ignore the pinned commit.

## Claims assessment

- "Token never printed or stored" -> **supported** for `.git`, argv, URLs and printed output, by the tests above and an on-Colab scan after every git call. The token remains only in kernel memory and in the git process's environment while it runs (note 4).
- "All runs of one results root use the same code" -> **supported**: the pin and dirty guard in `run_queue`, the detached checkout in notebook 02, and the commit refusal in `compare`.
- No EXP-001 result claims exist yet.

## Next allowed step

- EXP-001 may launch. Run notebook 02 with `SMOKE = True` on Colab first (note 1), then the real run with `SMOKE = False`, after checking note 6.
- Notes 2 to 5 are optional hardening. They may be done before launch, but any code commit made after the full root is pinned requires a new `DRIVE_ROOT`.
