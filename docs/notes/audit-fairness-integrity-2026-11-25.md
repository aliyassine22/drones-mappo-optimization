# Audit: fairness, result integrity, hard-coding and tracking (2026-11-25)

Four read-only agents reviewed branch `notebook-walkthrough` (= `phase-4-baselines` + the notebook):
1. fairness across methods (Opus),
2. evaluation integrity,
3. hard-coding and provenance,
4. our own additions (notebook and notes).

Nothing was edited or run. I spot-checked the key hard-coding claims against the code and they hold. Many line numbers in agent 3's report are wrong (it cites lines past the end of `algos/mappo.py`, which has 356 lines), so references below without a line number come from that report and should be located by search.

## Bottom line

- **No privileged-information leak was found.** No actor or scripted policy reads the true target, the global belief, unreceived scans or link state.
- **Evaluation is paired** (same missions, same radio traces) **and the splits don't overlap.**
- **Nothing is deliberately rigged.** But there are several ways results could end up **inflated or unfair by accident**. Fix these before any baseline or G-increment run counts.

## 1. Fairness across methods

| Sev | Issue | Evidence | Favours | General fix |
|---|---|---|---|---|
| High | Hyperparameters were tuned only for B4 (EXP-000, about 16e6 steps). B5–B7 and every G-increment inherit them untuned. The B/E choice is still open, and E was added after the results were seen | `experiments/EXP-000-b4-tuning.md`; `experiments/run_pilots.py` is hard-wired to `b4_mappo.yaml` | B4; it also makes weak B6/B7 look easy to beat | One tuning protocol (same grid, seeds and budget) for every learned method, or none. Lock the rule before running B5–B7 |
| High | The evaluation action rule (OQ-15, sampled vs mode) can flip rankings. B4's mode-action time ranges from 23.7 s to 43.7 s | EXP-000; `eval/rl_eval.py` defaults to mode | Whichever method ends with low entropy | Fix one rule for all learned methods before seeing B5–B7 or G results; report both on validation |
| High (G1) | G1 rollouts don't stop at detection. If steps after the real detection aren't counted against the budget, G1 gets free samples | `algos/mappo.py:150,160,301` | G1 | Count every simulated joint step for every method; log gradient steps too |
| High (G1) | Learning curves come from training-rollout statistics, which use sampled actions, the training radio mix and, in G1, no real termination | `algos/mappo.py:161-165` | G1 (inflated `found`) | Build learning curves only from periodic checkpoint evaluation on fixed validation missions, through the same `run_crossed` path for all methods |
| Med | The scripted and CEM policies were tuned on the standard task (greedy constants, CEM radii, FixedScan's step-40 switch). The learned beliefs use the hard-task parameters | `baselines/scripted.py`, `baselines/cem_policies.py` | Learned methods on the hard variant | Re-tune CEM on hard with a declared budget, or label B1–B3 on hard as "untuned transfer" |
| Med | CEM was tuned on old seeds 1.2M–2.42M, with no overlap with the new splits. Its tuning compute (estimated under 1e6 steps) differs from RL's 2e6 × 5 seeds | `third_party/old-repo` training scripts | Mixed | Report tuning compute and seed ranges per method |
| Med | The two sides see information of different kinds. Learned actors get an exact Bayes filter but only a cell-level position and no velocity. Scripted policies get a max-stamp map plus continuous position and velocity | `belief/render.py`, `baselines/cem_policies.py` | Both ways | State it in the paper. Consider a belief-greedy scripted baseline on the same `ParticleBelief`, and the same velocity input for all learned methods |
| Med | B7: an on-policy Q critic with no target network, a one-step non-GAE advantage, and no approved design (OQ-16) | `algos/mappo.py:197-207` | B4 over B7 | Get OQ-16 approved, tune B7 the same way, and consider a λ-return COMA |
| Low | B6's `shaping_coef = 1.0` is untuned | `algos/mappo.py:41-42` | Handicaps B6 | Same tuning rule, or state it as fixed |
| Low | Each increment changes architecture as well: G2 needs a per-drone critic, G5a adds inputs, G3 changes the payload | guide §8 | The increment | Compare each increment against its own flag-off control on the same code path, as well as against B4 |
| Low | Policies receive the whole `env` object, so they *could* read `env.target()`. None currently does | `eval/run_matrix.py:43` | Nobody yet | Pass a restricted observation view, and add a leakage test for scripted policies |

## 2. Evaluation integrity (ways a number could look better than the truth)

| Sev | Risk | Evidence | General fix |
|---|---|---|---|
| High | Nothing enforces once-only use of test splits, and `eval_<split>.json` is silently overwritten | `eval/rl_eval.py`, `eval/splits.py` | An append-only evaluation ledger; refuse a test split if the method was already evaluated on it or isn't frozen |
| High | `--limit N` can evaluate part of a split, and the output doesn't record it | `eval/rl_eval.py` | Require the full split for test splits; record the mission count and id range |
| High | Only summary means are saved, so confidence intervals can't be recomputed | `eval/rl_eval.py` | Save per-mission, per-radio results for every run |
| High | `claim_supported` checks only that the interval excludes 0, and `seeds_agreeing` ignores the sign. **A significant loss can pass as a gain** | `eval/bootstrap.py:47-61` | Pass the improving direction per metric; require the interval and the agreeing seeds to be on that side |
| High | The confidence interval resamples missions only; variation between training seeds isn't included | `eval/bootstrap.py:29-44` | A two-level bootstrap (seeds, then missions), plus seed mean ± SD |
| Med | Silent fallback to a mid-training `checkpoint.pt` when `final.pt` is missing | `eval/rl_eval.py` | Fail loudly; record which checkpoint was evaluated |
| Med | The test_bullet split doesn't force PyBullet physics | `eval/rl_eval.py` | Derive the physics from the split name and record it |
| Med | Secondary metrics (duplicates, coverage, bytes) depend on episode length | `eval/run_matrix.py` | Report them alongside time and crash rate; never claim a win on them alone |
| Med | Validation is reused for every decision, and EXP-000 picks on sub-second gaps with 2 seeds and no CI | EXP-000 | Treat validation numbers as development-only; add CIs |
| Low | Many comparisons with no multiple-comparison correction | guide §9.4 | Pre-register the primary comparisons; label per-radio results exploratory |
| Low | Resumed runs append duplicate log rows | `algos/train.py` | De-duplicate by update index |

**EXP-000 (B vs E).** The record is mostly honest about the rule change. Still needed:
- Add the commit hash.
- Record the Gate 4 change as a dated amendment, without rewriting the original rule.
- Report the outcome under both rules.
- Create `docs/DECISIONS.md`, which guide §10.3 requires but doesn't exist.

## 3. Hard-coding (single source of truth)

Confirmed in code:
- `0.75` is a literal in the CEM policy (`baselines/cem_policies.py:136,143`) instead of `DETECTION_PROBABILITY`.
- Drift limits `0.095` and `0.04` are defined twice, in `belief/particles.py:23-24` and `sim/scenario.py:40-41`.
- `ENV_VERSION` is defined but never read.

Also reported:
- Arena margins 1/41 and 2/40 are literals in the belief.
- The step length of 0.5 s is written in three places.
- The recency constant 17 is shared by convention only (greedy and `SCAN_DECAY`).
- There are two different "duplicate scan" definitions.
- Belief settings (ESS fraction, jitter) and many `Config` keys exist only as Python defaults and are absent from `base.yaml`.
- The evaluation policy doesn't read `particles` from the run's config.
- A misspelled flag set to `False` passes silently.

`log1p(196p)` correctly uses `CELLS`, but it is a method-wide choice with no config key.

**Fix:** move every task constant into `sim/constants.py` or the difficulty spec, and every training setting into `base.yaml`. Add a test that fails if a duplicated literal diverges.

## 4. Tracking (so nothing gets lost)

What each run records today: the config (`config.json`, which is overwritten on resume), the seed, a per-update log and checkpoints.

Missing:
- the git commit and whether the working tree was dirty
- `ENV_VERSION`
- package versions and the device actually used
- the split range and `--limit`
- the action mode (shown only in a filename)
- the checkpoint hash
- an index of all runs
- a decisions log

Proposed lightweight system, fitting the existing docs:
1. **`runs/<d>/manifest.json`**, written automatically at the start of every train or eval run. It records the commit, dirty flag, diff hash, ENV_VERSION, versions, device, config hash, the command line and a timestamp.
2. **A header on every evaluation file:** checkpoint hash, split and range, mission count, action mode, physics, difficulty, particles, batch, policy and bootstrap seeds, plus the per-mission results.
3. **`config.json` written once.** On resume, refuse if the config changed.
4. **`experiments/INDEX.md`:** one row per experiment with its question, run directories, commit, status, result file and decision link.
5. **Experiments as data:** an `EXP-xxx.yaml` holding the candidates, seeds and selection rule, committed before the run.
6. **Tracked summaries in `results/EXP-xxx/summary.json`**, because `runs/` is git-ignored.
7. **`docs/DECISIONS.md`:** dated decisions, who decided, and which experiments used each one. Link the open questions to it.

## 5. Our own additions (notebook and notes)

| Sev | Issue | Fix |
|---|---|---|
| High | In the notebook demo, budget = missions × 100 × updates, so the learning-rate and entropy schedules decay about 300× faster than in a real run. This isn't disclosed. The Colab preset has the same problem | Keep the real budget and stop by update count, or disclose it and print the lr and entropy values |
| High | Every notebook comparison uses the reliable radio only, 50 missions and one seed. B3 CEM, the strongest scripted reference, is missing | Caption every table as "not a result"; mention B3; evaluate all five radios |
| High | The literature review says every link was opened, but its paper sections have no links, and MUTE/DG-MAPPO details aren't marked unverified | Add per-paper links and read status |
| Med | The three notes contradict each other on G2's novelty: "strongest" in the lit review vs "already done" (Dr.Reinforce) in the roadmap | Align them to the roadmap's verdicts |
| Med | Absence claims ("no paper does our whole method") and the thesis are written as findings | Rephrase as "not found in this pass" and "hypothesis to test" |
| Med | Numbers mixed across mission sets: "B4 ~22 s vs CEM ~15 s" compares 500 missions × 5 radios with 200 other missions. With E at 21.56 s, "learned is behind greedy" doesn't hold | State the mission set, radios, seeds and that each is a pilot without CIs |
| Med | "Best: B2 own scans" (20.6 vs 20.8 s) is noise | Say "tied"; use paired differences |
| Med | "Watch the belief shrink" doesn't match the output, which shows the belief spreading because of drift | Reword |
| Med | Colab setup: no assertion that numpy is 1.26.3; torch and matplotlib unpinned; GPU silently switches to the larger preset; versions and code identity not saved | Assert the versions; record versions, preset and commit/zip hash with the run; state that Colab and local numbers aren't comparable |
| Med | Uncommitted zip-upload change: assumes no top-level folder in the zip, silently reuses a stale folder, doesn't record the zip's hash, doesn't check the Drive path | Assert `sim/` exists after extraction; record the hash; give clear errors |
| Low | Selected examples (the drone furthest behind, the largest-gap record) are disclosed only in code comments. The plotted belief isn't the `log1p` input the networks see | Say so in the prose |

## 6. Fairness and reporting rules to adopt

1. One tuning protocol for every learned method, fixed in advance, or no tuning. Report tuning compute for every method, including CEM and the hand-tuned scripted policies.
2. Fix the evaluation action rule (OQ-15) for all learned methods before seeing new results.
3. Budget = every simulated joint step, for every method.
4. Learning curves only from periodic evaluation with real termination on fixed validation missions.
5. Compare each increment against its own flag-off control **and** against B4.
6. Re-tune scripted and CEM policies on the hard variant, or label them untuned.
7. One source of truth for task constants and training settings.
8. Write down the information asymmetries between scripted and learned methods.
9. "Gain" means the improving direction, with a CI that excludes zero and at least 4 of 5 seeds agreeing **in that direction**, plus a two-level bootstrap.
10. Every result carries: commit, ENV_VERSION, config hash, flags, checkpoint, all seeds, split and range, mission count, physics, difficulty, action mode, the per-mission raw file, and the number of times this split and method have been evaluated.

## 7. Suggested fix order (code-only, no experiments)

1. Bootstrap direction check and two-level CI; save per-mission results (the inflation risks).
2. Test-split ledger; full-split requirement; no checkpoint fallback; explicit action mode; physics from the split name.
3. Provenance: `manifest.json`, `experiments/INDEX.md`, `docs/DECISIONS.md`.
4. Single source of truth for constants and config; flag validation.
5. Budget counting and periodic-evaluation learning curves, needed before G1.
6. Notebook and notes corrections.

Each fix should be its own small commit with a test. None of them changes environment behaviour, so `ENV_VERSION` stays 1.0.
