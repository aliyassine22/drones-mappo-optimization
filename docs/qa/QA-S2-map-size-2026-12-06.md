# QA verdict: Gate S2 (EXP-012 infrastructure: map size, size-free networks, fine-tuning) + EXP-012 pre-registration - FAIL

Attempt 1. Reviewer: independent QA (did not write the code). Worktree `feat/scalable-teams`, HEAD 3417251; code under review `git diff 42586b6..HEAD` (229c2af, c7ae224, 3417251). Spec: docs/SCALABLE_TEAMS_PLAN.md section "EXP-012 infrastructure: map size (Gate S2)" (fixed at 42586b6, before code); D-021 to D-027; experiments/EXP-012-scaled-transfer.md (draft pre-registration + pilots).

**Summary.** The implementation is correct as far as I could check, and I found no leakage path. The default 42 m map is bit-identical to the base: I re-ran the equivalence myself (46/46 identical) and added 28 extra S0/EXP-011 fingerprints, all identical. The 61791fc golden reproduces exactly at 61791fc and at HEAD. The full suite fails only the 6 D-025 goldens. The arena values match the pre-registered table exactly.

The gate still fails, for three reasons, all cheap to fix:
- **Tests miss several core mechanisms.** 14 of 29 mutants survive, including the own-cell gather channel, evaluation run on the wrong map with a correct header, particle clipping at 40 m on a 60 m map, particle count not scaled, and the value normaliser not loaded on fine-tune.
- **compare is too loose for EXP-012 labels.** The RUN_FIELDS exemption lets a mislabelled run through.
- **The decision rules are not pinned down.** The interval type, metric, action rule and analysis command for the primary transfer rule are not specified, and no analysis tool exists yet for the rung layout.

No source change is needed for correctness. Blockers 1 and 2 need test and compare changes; blocker 3 needs text in the record only.

## Gate criteria (docs/SCALABLE_TEAMS_PLAN.md, "Gate S2 checks", plus the caller's list)

- [x] **Default map bit-identical, same machine (D-025).** I extracted 42586b6 and HEAD with `git archive` into scratch directories and ran `experiments/s0_equivalence.py` in each: **46 identical, 0 different**. My HEAD output also equals the committed results/s2/equivalence_head.json (46/46).
- [x] **Extra equivalence (mine, beyond s0_equivalence).** s0_equivalence covers only the pre-S0 paths, so I wrote a scratch script with 28 more fingerprints. Every one was identical between 42586b6 and HEAD (**28/28**). It covers:
  - g1t_noid training at 3 drones;
  - g1t_noid + critic.pooled training at 2 and 5 drones;
  - B1, B2 and B2r at 2, 5 and 6 drones on the standard and private tasks;
  - scenario draws and radio traces at 2, 5 and 6 drones;
  - an IdFreeActor sampled evaluation at 5 drones.
- [x] **Full suite at HEAD (venv python):** 419 tests, **6 failed, all D-025 goldens**: test_g1 b3bd823, test_g1t a44b784, test_g1t_hard 158a0e3, test_g2 flag-off, test_private_reports ×2. All 44 tests in tests/test_map_size.py pass.
- [x] **61791fc g1t_noid fingerprint.** I extracted 61791fc into a scratch directory and ran `tests/_g1_golden.fingerprint` with `{reward.expected_detection, reward.time_aligned, actor.no_drone_id}`, gamma=1.0, time_cost=0.01. The output equals tests/data/g1t_noid_cpu_fingerprint_61791fc.json exactly. The HEAD test also passes. 61791fc is the EXP-011 run commit (EXP-011 record line 53; QA-EXP011 line 18).
  - Registering this commit in `compare.GOLDEN_PARENTS` is acceptable under D-025. It is a same-machine proof that the g1t_noid path is unchanged from 61791fc to HEAD, which is exactly what `--parent-commit` needs for Gate S.
  - Note: this golden is machine-specific the other way round from the existing six. It passes here and will probably fail on the other collaborator's laptop. Record that in D-025 or the test docstring.
- [x] **Arena rules match the pre-registered table** (code reading plus tests):
  - grid 16/18/20; time limit 114/129/143;
  - scattered loss slots 28/32/36; burst5 30/30/35; burst25 25/25/25;
  - particles 2675/3385/4180;
  - report box ×s; clips 2..L−2 (start), 1..L−1 (path), 0..L (forecast);
  - starts at y = 8, centred on L/2, spacing min(9, (L−6)/(n−1));
  - time channel t/H; scripted sectors of width L/n.
  - I recomputed the loss fractions (24.6/26.3/21.9 %, 24.8/23.3/19.4 %, 25.2/24.5/17.5 %): they match the plan.
- [x] **Grep for 42 m constants across the package.** Every remaining use is on a default-only path or behind a refusal:
  - `algos/critics.py`: fixed-grid networks; Config refuses size ≠ 42 without net.size_free.
  - `baselines/cem_policies.py`: refuses size ≠ 42.
  - `sim/env_pz.py`: has no size parameter, so it refuses by construction.
  - `sim/constants.cell_index`: only on `arena.original` branches.
  - Stale docstrings: run_matrix.Outcome ("scored at 100 steps (50 s)"), Trainer.collect ("at most 100 steps"), render docstrings ("14 × 14").
- [~] **Information rules at 60 m with 6 drones.** Radio-off and lossy-oracle are tested at 60 m (oracle at 60 m cell centres; it catches M01). **Private reports at 60 m are listed in the plan's Gate S2 checks but not tested.** Config refuses non-standard tasks at other sizes, but VecSearch, `scripted_eval --difficulty` and `rl_eval --env-variant` still accept them (I confirmed VecSearch accepts `hard` at 60 m).
  - My spot check of private at 60 m, 6 drones, 50 missions, 2048 particles: initial ESS 0.986, global posterior mean error 3.26 m, against 0.989 and 3.22 m at 42 m. So the scaled importance weights look right, but nothing pins them (M17 and M28 survive).
- [x] **Leakage.** At other sizes the actor still receives only its local belief (own scans plus delivered records), own position, own scan recency and t/H. The critic receives the global belief, pooled local beliefs, the drone count and time; never the true target. Delivered-record oracle equality holds at 60 m (test_map_size lines 154–180).
- [~] **Size-free networks.**
  - Correct on reading:
    - the gather uses raw obs channel 1, which is the own-position one-hot in `actor_obs`'s stack [local, position, recency, time];
    - the trunk rescales only channel 0 with the input's H·W;
    - the critic rescales 3 probability channels and leaves the count and time channels raw;
    - outputs are equivariant (actor) and invariant (critic); there is no grid-size parameter.
  - Config validation is complete: size ≠ 42 needs net.size_free; net.size_free needs both earlier flags; standard task only; init_from and init_sha256 go together; a freeze needs init_from.
  - **But the gather channel is untested (M03 survives)**, as is the cells rescaling (M09).
- [~] **Fine-tuning.**
  - Verified:
    - the sha256 check (M05 caught);
    - the network-flag check;
    - actor and critic loaded (M21 caught);
    - the optimizer is fresh (Adam is built before `_init_from`, and its state is not loaded);
    - steps and progress start at 0, so the learning rate decays linearly over the 3e5 budget;
    - the actor is frozen for exactly updates 0..4 (grads set to None before clipping and `opt.step`, so Adam skips them and creates no moment state). M04 and the off-by-one M22 are both caught;
    - the train CLI records `init_from` (absolute path) and `init_sha256`;
    - resume re-runs `_init_from`, then `load(checkpoint)` overwrites it (correct).
  - **Value-normaliser loading is untested (M08 survives).**
  - Not specified in the plan: the entropy coefficient also restarts from `entropy_start`.
- [~] **Evaluation records.**
  - In place: headers and ledger carry `size`, and `train_size` is in the header; compare refuses mixed sizes (M19, M20 caught); missing `size` defaults to 42; EXP-012 labels exist; Modal `run_rung` checks that the source is done, resumes (retries=2) and evaluates at the rung by default; `eval_transfer` passes `--size` and copies done.json.
  - **Not verified by any test:** that rl_eval and scripted_eval actually *run* at the recorded size (M10, M23 survive), and that rl_eval and the trainer scale the particle count (M11, M12 survive).
  - **The compare RUN_FIELDS exemption is broader than needed** (blocker 2).
- [ ] **Pre-registration complete and unambiguous before runs:** not yet (blocker 3).
- [x] **Pilots and budget measured before the gate closes** (the plan's requirement). Pilots at c7ae224 on seed 900 report time per update and a cost estimate of about $20 against about $21 left. The record correctly says the implementer asks the user before any run.

## Blocking issues (must fix before PASS)

1. **Add tests for the new mechanisms whose mutants survive.** Each sub-item gives the smallest test that kills the mutant. No source change is needed.
   - (a) **M03, own-cell gather channel (`POSITION_CHANNEL = 2` survives).** Build obs with the position one-hot at (r, c) and some other one-hot pattern in channel 2. Compute `f = actor.trunk(x)` and `expected = actor.head(actor.mlp(cat[f[:, :, r, c], f.mean, f.amax]))`, then assert it equals `actor(obs)`. The current "moved" check changes the trunk input too, so it passes for any channel.
   - (b) **M10 / M23, evaluation not run at the recorded map.** Dropping `size=` from `run_crossed` in rl_eval.evaluate or scripted_eval.evaluate_policy still passes, because only the header is checked. Assert something that only the real map produces, for example:
     - in test_rl_eval_at_another_map_size, a miss is scored 71.5 s (143 steps) and `time.max() == 143` with `--size 60`; or
     - monkeypatch `eval.run_matrix.VecSearch` to record `size`.
     Do the same in test_scripted_references_at_other_map_sizes. A silently mis-mapped evaluation with a correct header would invalidate every EXP-012 number.
   - (c) **M18, particle prior clip at 40 m on a 60 m map.** Assert that at 60 m the initial particles reach above 40 where the report allows it, for example `b.x0[..., 1].max() > 40`. Better, check that x0 equals `clip(report + N(0, σ), 2, 58)` recomputed from the 905 stream. The current check `x0.max() <= 58` cannot fail. With the reports reaching y = 42.9 at 60 m, this bug would truncate the belief.
   - (d) **M11 / M12, particle count not scaled** in `rl_eval.evaluate` and in `Trainer.collect`. The test only reads the `Trainer.particles` attribute. Assert `belief.n == arena(size).particles(base)` inside a collect (spy on `ParticleBelief.from_env`) and inside `evaluate` (spy on `ActorPolicy`).
   - (e) **M08, value normaliser not loaded on fine-tune.** Assert `t.norm.state() == torch.load(src)["norm"]` right after construction.
   - (f) **M16, public forecast clipped at 42 on a 60 m map.** Greedy uses this forecast, so the reference changes. Assert `scenario.forecast(t)` at 60 m equals `clip(report + est·t, 0, 60)` for a t where that exceeds 42.
   - Recommended in the same change, not required: M09 (trunk uses H·W cells), M15 (pooled critic time channel equals 1/143), M17 and M28 (private box at 60 m). Alternatively, refuse non-standard difficulties at other sizes in `VecSearch` itself rather than only in Config; then M17 and M28 no longer matter.

2. **compare: make EXP-012 label provenance explicit instead of exempting it.** `check_configs` skips `init_from`, `init_sha256`, `size` and `drones` whenever an EXP-012 label is involved, and `load()` never checks those fields per label. I confirmed that `check_configs` accepts a config labelled `g1t_sf_scratch` that has `init_from` set and was trained at 6/60, compared with a `g1t_sf_ft` run trained at 4/48. M27 (exempting RUN_FIELDS for every label) also survives.
   - Smallest fix, in `load()` next to the LABEL_SETTINGS check:
     - `g1t_sf_ft` requires a non-empty `init_from`/`init_sha256`;
     - `g1t_sf`, `g1t_sf_scratch` and `g1t_sf_x` require them empty;
     - `g1t_sf` requires training at (3, 42);
     - `g1t_sf_ft`, `g1t_sf_scratch` and `g1t_sf_x` require the training (drones, size) to equal the evaluation header's (drones, size).
   - Add one test with a mislabelled config. The exemption itself is otherwise safe: the evaluated map and team are matched through the headers (MATCH includes `drones` and `size`), and Z legitimately differs from F and C in training size.

3. **Pin down the EXP-012 decision rules in the record before any run** (text only; a deviation after this point would be post hoc).
   - **Transfer rule (Z and F, per rung).** State all of the following:
     - the metric: mean capped time, where the cap is H·0.5 s *at that rung* (50 / 57 / 64.5 / 71.5 s);
     - the action rule: sampled is decisive, mode descriptive;
     - the reference: the lowest mean capped time among B1, B2 and B2r at that rung, on the same missions;
     - the interval type. EXP-011 used "mission-level paired bootstrap of the seed-mean"; Fine-tune value says "two-level". Pick one per rule. They differ in width and can change a decision.
     - that "4/4 seeds better" means each seed's mean capped time is below the reference's.
   - **Analysis tooling.** Name the analysis command. `experiments/exp011_transfer.py` hard-codes `METHOD = "g1t_noid"` and the `n<k>` layout, so it cannot read `n<k>_s<L>/{g1t_sf, g1t_sf_ft}`. Say that a generalised script (method and rung directory as parameters, done.json hash check, and for F a check that `init_sha256` equals source seed s's done.json hash) will be written and tested before the evaluations are read.
   - **compare commands.** Write them out:
     - Gate S: root holding `g1t_noid` (exp011) and `g1t_sf`, `--parent-commit 61791fc…`, sampled, capped time, non-inferiority margin +0.5 s;
     - F−Z and F−C per rung: `--root <exp>/n<k>_s<L> --methods g1t_sf g1t_sf_ft g1t_sf_scratch --scripted <exp>/n<k>_s<L>/scripted`, with F seed s initialised from S seed s, as `run_rung` does.
   - **Hypotheses and claim language.** Add explicit hypotheses (H1 Z transfers; H2 F > Z; H3 F > C, attributing the gain to pre-training) and state that a null result is reported as "not shown".
   - **Gate S confound.** State that Gate S changes two things versus g1t_noid (critic.pooled + net.size_free). It is therefore a source-quality (non-inferiority) gate only, and no gain or loss is attributed to either change.
   - **Multiplicity.** Say that 3 rungs × 2 arms (transfer) plus 3 × 2 (fine-tune value) decisions are made without correction, or name the correction.
   - **Record these design facts:**
     - the budget is counted in survival-weighted steps (D-012), so F, with a better policy, gets more simulated steps and updates than C for the same 3e5. Report `steps_simulated` and update counts for both;
     - the entropy coefficient restarts at `entropy_start` and anneals over 3e5 for F and C;
     - the "capped time along the ladder" descriptive mixes different caps.

## Non-blocking notes

- **Sweep rows.** Rows run every 5 m from 8 to at most L−4 m (`range(8, L−3, 5)`), so the top margin grows from 4 m (42) to 5, 6 and 7 m (48, 54, 60). The plan only says "lanes scaled with the sector". This choice was made before any result and is fine, but add it to the plan table.
- **Actor gradient during warm-up.** `diag["grad_actor"]` is logged before the warm-up sets the grads to None, so the logs show a non-zero actor gradient for updates 0–4. This is cosmetic; consider logging 0 or adding a `frozen` flag to the row.
- **Particle count in headers.** Evaluation headers record `particles` = 2048 (the base count), not the count actually used (2675/3385/4180). Consider adding `particles_used`.
- **Fine-tune source hash.** `run_rung` fine-tunes from `final.pt` without checking it against the source's done.json hash at launch. The analysis check in blocker 3 covers this.
- **Evaluation time is not covered by the pilots.** My CPU measurement: a sampled evaluation of 20 missions × 5 radios takes 13.8 s at 3/42 and 27.0 s at 6/60. `eval_transfer` runs both action rules inside one 3600 s timeout. Watch the first 60 m evaluation.
- **Budget.** About $20 of about $21 leaves no margin, and evaluation costs are partly estimated. Agree a priority order with the user: S → Gate S → Z + scripted → F/C → X last, with X's seed count the only adjustable item, as the record already says. No run before the user agrees.
- **Pilot clip fraction.** 0.02–0.06 at the larger rungs, below the 0.05 band early in training. Watch it in F and C, which are short runs where early-training behaviour dominates.
- **M24 (critic pooling mean-only).** It survives, but it is a design-level mutation; an architecture test is optional.
- **STATUS QA column.** I did not update docs/STATUS.md. The caller restricted my writes to this file, and STATUS has no Gate S2 row yet. The implementer should add the row with this verdict.

## Mutation testing (scratch copy of HEAD, tests/test_map_size.py, 29 mutants)

| id | mutation | result |
|---|---|---|
| M01 | particles use 42 m `CENTERS` at other sizes | caught (lossy oracle) |
| M02 | `_block` uses horizon 100 | caught (loss slots) |
| M02b | `radio_trace` uses horizon 100 | caught |
| **M03** | gather `POSITION_CHANNEL = 2` | **survived** |
| M04 | skip the actor freeze | caught |
| M05 | ignore init sha | caught |
| M06 | report box not scaled | caught |
| M07 | starts centred on 21 | caught |
| **M08** | value normaliser not loaded | **survived** |
| M09 | trunk rescales with 196 cells | survived |
| **M10** | rl_eval does not pass size to the env | **survived** |
| **M11** | rl_eval particles not scaled | **survived** |
| **M12** | trainer collect uses `cfg.particles` | **survived** |
| M13 | Greedy uses 42 m centres | caught |
| M14 | actor time channel t/100 | caught |
| M15 | pooled-critic time channel t/100 | survived |
| **M16** | public forecast clipped at 42 | **survived** |
| M17 | private report box not scaled in beliefs | survived (private path) |
| **M18** | particle x0 clip 2..40 at 60 m | **survived** |
| M19 | compare MATCH without size | caught |
| M20 | ledger without size | caught |
| M21 | init does not load the actor | caught |
| M22 | freeze off by one (`<=`) | caught |
| **M23** | scripted_eval does not pass size | **survived** |
| M24 | pooling mean+mean | survived (design) |
| M25 | Sweep lanes not scaled | caught |
| M26 | burst count fixed at 25 slots | caught |
| **M27** | RUN_FIELDS exempted for every label | **survived** |
| M28 | private `report_view` clipped to the 42 m box | survived (private path) |

15 caught, 14 survived. The rows in bold are covered by blockers 1 and 2.

## Re-checked numbers

- Equivalence, 42586b6 vs HEAD, this laptop: reported 46/46 identical; reproduced **46/46**, and my HEAD output also matches results/s2/equivalence_head.json 46/46.
- 61791fc g1t_noid fingerprint: reproduced **exactly** at 61791fc (weights sha 81ae1f14…, both rows), and at HEAD.
- Arena table (grid, H, loss slots, particles) and loss fractions: reproduced exactly.
- Suite: reported "expected failures only the 6 D-025 goldens"; reproduced (6 failed of 419).
- Pilot cost and time per update (Modal T4): not reproducible locally. My CPU evaluation timing ratio of about 2× from 3/42 to 6/60 is consistent with a heavier but feasible evaluation.

## Claims assessment

- "Default map and all earlier code paths bit-identical" → **supported** (46/46 + 28/28 same-machine, 61791fc golden, suite).
- "Implementation follows the pre-registered Gate S2 spec" → **supported on reading and by the arena tests**, with test gaps (blocker 1). There is one unspecified implementer choice (Sweep rows) and one untested spec check (private at 60 m).
- "Size-free networks equivariant and running at every grid" → supported. The gather is correct but untested (blocker 1a).
- "Fine-tune loading and warm-up freezing tested" → freezing **supported** (M04, M22 caught); loading **partly** (actor and critic yes, normaliser untested).
- "compare/ledger refuse mixed sizes" → **supported**. Label provenance is too loose (blocker 2).
- EXP-012 results: none yet; no claims to assess.

## Next allowed step

- No EXP-012 run (S, Z, F, C, X) yet. The implementer may fix blockers 1–3. These are test additions, a small compare check, and record text; no change to `sim/`, `belief/` or the networks is needed. After that, re-run the suite and s0_equivalence base vs head, if any package code was touched. Then request Gate S2 QA attempt 2.
- After PASS, the implementer must still ask the user about the about $20 budget before launching runs.
