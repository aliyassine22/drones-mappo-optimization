# Implementation analysis against the gaps (2026-11-25)

This is a read-only review of branch `phase-4-baselines`. Three agents did the work: one Sonnet agent on `sim/`, `belief/` and the radio; one Sonnet agent on `algos/`, `baselines/` and `eval/`; and one Opus agent on G1–G6 readiness against [the literature review](literature-review-2022-2026.md). No experiments were run, because the owner's hold is in place. A "tested" item below means a test exists.

## Where the code stands

- **Phases 0–3 are built and match the spec.** This covers:
  - arena, steps, moves and scan
  - detection (r = 3.4 m, Pd = 0.75, no false positives)
  - drift prior
  - a 2048-particle filter with exact delayed miss updates
  - per-viewer beliefs and resampling (OQ-10)
  - 14×14 rendering with log1p(196p) (OQ-17)
  - an 8-record radio ring over 6 links, where each lossy condition blocks exactly 25 of 100 slots
  - bytes = 4 + 4·records

  Each item has a test, and several are checked against the old repo.
- **No privileged-information leak was found on the actor side.** There are exact-key-set tests, perturbation tests, and tests that each drone's belief is isolated.
- **Phase 4 code is in place, but nothing has been run.**
  - B1–B3 are tested against the old repo. Those tests skip when `third_party/old-repo` is missing.
  - B4–B7 share one `Trainer`, `algos/mappo.py`.
  - There is no `EXP-baselines.md`, and Gate 4 QA has not run.
  - `configs/base.yaml` still holds the defaults; the EXP-000 B/E decision has not been applied.
- **MAPPO core:** no bugs were found in GAE, masking, advantage normalisation or chunked gradients.

## Issues found

| Severity | Where | Issue |
|---|---|---|
| Medium | `eval/rl_eval.py:81,88` | Nothing stops a test split from being evaluated more than once. The once-only rule is a convention, and the result file is overwritten. |
| Medium | `eval/rl_eval.py:82-90` | Evaluation defaults to **mode** actions, but training samples. EXP-000 shows these differ a lot (34.06 s against 22.75 s for B, seed 901). This is OQ-15. |
| Medium (design) | `algos/mappo.py:201-207` | B7 replaces the V-critic with a counterfactual Q and uses a one-step advantage instead of GAE. B7 against B4 therefore changes the critic family and the estimator, not only the credit. This is OQ-16. |
| Medium | `sim/radio.py:93-99` | Bytes are charged for the whole 8-record ring every step, including records already delivered. The byte figure measures ring occupancy, which is a trap for G3's byte cost. |
| Medium | `sim/env_core.py:131-149` | Stepping past step 100 indexes out of range. Only the `done` flag protects against this. |
| Low–medium | `algos/mappo.py:110,255-271` | Actor and critic share one Adam optimiser and one joint grad-norm clip. There is no value clipping or Huber loss. Yu et al. 2022 do this differently. |
| Low–medium | `belief/particles.py:182-197` | After a viewer resamples, the jitter makes later miss updates inexact for that viewer, which the docstring overstates. The per-(mission, viewer) loop is in Python. |
| Low | `algos/mappo.py:55-76` | `ValueNorm` is cumulative with no decay and is a single scalar. G4 needs one per head. |
| Low | `train.py`, `mappo.py:100` | Flag names are not validated, so a mistyped flag passes silently. |
| Low | `eval/rl_eval.py:89`, `mappo.py:336` | Evaluation falls back to a mid-training `checkpoint.pt` if `final.pt` is missing. The default evaluation seed is fixed at 0. |
| Low | `cloud/modal_app.py:4` | It mentions a `train_batch` that does not exist, so there is no training entry point on Modal. |
| Low | `sim/constants.py:5` | Nothing reads or stamps `ENV_VERSION`, and no test pins it. |
| Low | `eval/bootstrap.py` | `seeds_agreeing` checks agreement in either direction, and nothing combines results across the 5 training seeds. |

## Readiness per gap

| Gap | Size | What exists | What must be built | Novelty after review |
|---|---|---|---|---|
| G1 | S–M | `q_t` (`particles.py:167-179`), already calibrated; GAE already takes a per-step discount | A mode that does not end on detection; a reward swap in `collect`; a γ̃ tensor; survival weighting S_t | **Reframe.** For one drone, q_t is the same quantity as Ewers 2025's newly seen mass. What is new is the multi-drone overlap, γ̃, and the measured variance drop. |
| G2 | S credit, M overall | `q^{-i}` is `detection_probability` with one scan masked | A per-drone critic with a drone ID (open Gate 0 note); the w_I = 0 arm must use the same critic | **At risk as worded.** Analytic difference rewards are old (Wolpert/Tumer; Dr.Reinforce ~2020–21). Claim exact D_i on the Rao-Blackwellized posterior inside MAPPO. |
| G3 | L | Delivery rows, `link_up`, ring, byte constants | Send action (`env_core.py:24` raises); per-step payload and byte accounting; a counterfactual receiver belief without the packet; U*(a,j) | **Medium–high threat** from MUTE 2026 and ET-MAPG 2025. Reframe as exact per-receiver valuation under burst vs scattered loss. |
| G4 | M | Per-agent tensors in the IPPO/COMA branches | Three heads; one ValueNorm per head; per-stream normalisation in place of `mappo.py:223` | **Keep, modest.** Differentiate from IRAT 2022. |
| G5a | M | `info["link_up"]`; TV_i is one line from `grids` | Expose message ages; per-link bytes; critic channels (reserved at `render.py:58`) | **Keep, but scope it.** The critic already sees every belief, so only link state and message age are new information. |
| G5b | L | — | A GAT critic | **At risk** from DG-MAPPO 2026. Treat as an ablation only if G5a helps. |
| G6 | S | Entropy and lr schedules keyed on `progress` | A weight schedule | **Keep, low.** Claim objective recovery, not invariance. |

## Design changes suggested by the literature

1. **G1: survival weighting.** B4 drops γ^t as well, so dropping it is consistent. The real issue is S_t = Π(1−q_k). Termination applies it automatically in B4. G1's rollouts that do not end on detection weight late states fully, so without S_t the "same objective" claim (guide:333) holds for the return but not for the gradient.
2. **Split G1 into G1a and G1b.**
   - G1a: the q_t reward with real termination. It is already unbiased and is an Ewers-style arm.
   - G1b: γ̃, rollouts that continue past detection, and S_t weighting.
   - Each is a single change, which fits the one-change rule better than the current G1. Decide step accounting first: `mappo.py:301` counts steps after a detection against the budget.
3. **G2: scan bonus.** D_i ≥ 0, so w_I > 0 rewards scanning over moving. Measure scan rate. Add exact 3-agent Shapley (8 coalitions) as a config-only ablation.
4. **Split G3 into G3a and G3b.**
   - G3a: a send action on the team reward, plus always, never and send-if-novel controls. This is in effect an ET-MAPG-style trigger.
   - G3b: the C_i credit, best paired with G6 because of double counting.
5. **G4:** per-stream normalisation is already in the guide. PAPO-style priority-preserving mixing would be a separate flag after G4. Normalising a small stream inflates it, so w_I stops acting as a scale.
6. **G6:** add fixed-weight, abrupt-removal and potential-based (PBIM/ADOPS) arms. These are config-only.

## Baselines

- **Phase 4:** the `off` and `reliable` radio conditions already act as no-comm and full-comm anchors. Add a blackout condition and an age-of-information metric at evaluation only.
- **Inside the increments:**
  - The Ewers Δp reward is G1a.
  - Exact Shapley is a G2 ablation.
  - The always, never and send-if-novel senders, and the ET-MAPG-style sender, belong to G3a.
- **Before any test-split use:** add one strong credit baseline. GPAE is preferred, since HAPPO's sequential update fits a shared actor poorly. The cost is about 10 runs, roughly 3 h on the GPU laptop. Skip CORA unless a reviewer asks.

## Project-level risks

- **Scripted planners beat learned policies:** B4 takes about 22 s, CEM about 15 s, radio-aware greedy 21.8 s.
  - Keep RQ1 relative to B4–B7, with B3 shown in every table.
  - Use the 5e6-step run to tell under-training from a real ceiling.
  - Behaviour cloning toward CEM, or a planner hybrid, would be separate increments after G6.
- **Communication may not matter:** old results showed silence near reliable, the first pilot was identical across four radios, and AgentComm-Bench also shows a small gain.
  - First run the guide's own check (guide:291): for B3 on the hard variant, is `off` clearly worse than `reliable`?
  - This is a scripted, validation-only check that takes minutes. It is still an experiment, so it waits for the hold to lift.
  - Pre-register a threshold and a fallback before the 40 baseline runs.

## Decisions for the owner, ranked

1. **Run the communication-gap check before any baseline training** once the hold lifts, with a pre-registered threshold and fallback.
2. **Training setting:** choose E and log it openly as a change to the rule. B misses Gate 4's clip-fraction band. Decide OQ-15 (mode vs sampled evaluation) at the same time.
3. **G1:** approve the G1a/G1b split, S_t survival weighting and the step-accounting rule before G1 starts.
4. **G3:** restructure it into G3a and G3b, conditional on decision 1, and reframe it against MUTE and ET-MAPG. Treat G5b as optional. Read the full MUTE and DG-MAPPO papers first.
5. **Baseline scope and compute:** add GPAE before the test split. Run the baselines on the laptop (11–14 h), since Modal at about $12 exceeds the $7 budget. Check Dr.Reinforce and the Tumer line before claiming G2's novelty.

Small code fixes that do not change results, each worth its own commit:
- a once-only guard on test-split evaluation
- an explicit `--actions` argument with no silent default
- validation of flag names
- an `ENV_VERSION` stamp in run outputs
