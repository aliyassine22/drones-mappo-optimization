# Status

**2026-12-06, EXP-017 G3 Communication Credit: DROP by the pre-registered rule; QA PASS WITH NOTES (docs/qa/QA-EXP017-2026-12-06.md).** Private-reports variant, seeds 0-3, Modal commit ece7252, about $13.88 (experiments/EXP-017-g3-comm-credit.md, results/exp017/).
- G3 - G1-T parent: capped time +0.20 s [+0.04, +0.36] (upper end above the +0.30 s margin, non-inferiority fails); bytes -439 [-523, -360], 4/4 (-35%, claim).
- G3's learned send rule is not distinguishable in time from its own always-send (+0.02 s [-0.15, +0.19]) and uses 38% fewer bytes. Whether the slowdown is in the movement policy is inconclusive (+0.18 s [-0.01, +0.36]). Send action alone (G3a): -13% bytes, time non-inferior within the margin.
- Value of communication on this variant: about 1.8-2.2 s (never-send vs always-send). The G1-T parent beats B3 Transit by 3.37 s [2.88, 3.87] here.
- Next (needs the user): by D-017, G4/G5b/G6 only if G3 is kept; G5a or a pre-registered lambda / w_C tuning of G3 need budget (about $37.7 of the credit spent).

**2026-12-05, EXP-016 test split (awaiting QA):** test_fast was used once, sampled actions, seeds 0–3, all methods (experiments/EXP-016-test-split.md).
- G1 − B4 −9.22 s [−10.28, −8.15], 4/4, and G1-T − B4 −9.54 s, 4/4: both gain claims replicate.
- G1-T − G1 −0.32 s [−0.83, +0.21], 4/4: **not confirmed on test** (it was a claim on validation).
- G1-T vs B3 Transit −0.41 s [−1.24, +0.41]: not significant.
- The learned methods are about 0.7 s slower on test than on validation; the scripted ones are not.
- test_bullet is not used yet.

**Current (2026-12-04):** Best method **G1-T time-aligned objective: 12.56 s** (standard, validation, 4 seeds; −0.48 s vs G1, 4/4), the parent for later increments (D-018). *Caveat (EXP-011 QA note 2, 2026-12-06): re-trained at another commit, G1-T vs G1 is −0.39 s [−0.82, +0.05], not meeting the claim rule; treat the gain as small and not robust.*
- **Scalable teams (branch feat/scalable-teams):** EXP-011 PASS WITH NOTES: the ID-free G1-T actor is non-inferior at 3 drones and transfers zero-shot to 2, 4, 5, 6 drones.
- **Scalable teams, test split (EXP-015, 2026-12-07, QA PASS WITH NOTES):** at 4/48, 5/54, 6/60 m zero-shot and fine-tuned transfer beats the best untuned heuristic (−9.8 to −11.2 s); fine-tuning gains at 6/60 only; F beats rung-trained vanilla MAPPO (−3.4 to −4.4 s); F vs re-tuned CEM: no difference shown at any rung (equivalence not tested); F's standing relative to CEM depends on communication at every rung, and without radio CEM is faster at 5/54 and 6/60. Withdrawn validation claims: H4 gain at 5/54 (EXP-012), F better than CEM at 4/48 (EXP-014).
- **EXP-010 ablation (QA PASS WITH NOTES):** the time cost alone reproduces the gain (−0.54 s vs G1, 4/4); γ = 1 alone was worse (+1.01 s).
- **EXP-009 (QA PASS WITH NOTES):** G1-T was not shown to transfer to the hard task (+0.38 s [−0.43, +1.21], 1/4, inconclusive).
- Modal spend for these two: about $6.15. G1 holds on the hard task (−10.05 s vs B4) and is non-inferior to the best CEM-tuned scripted policy under all four model mismatches. The private-reports variant makes communication matter and is the G3 test bed (D-019). All experiments EXP-001 to EXP-008 have passed QA (with notes). The paper is updated with all results (paper/PAPER_STATUS.md). **Next (needs the user):** G3 Communication Credit on the private variant: learned baselines plus G3, about $8–10, which needs the budget raised above $25 (about $22 spent). Owed: test-split evaluation (final), gradient-variance proxy, follow-ups in docs/OPEN_QUESTIONS.md.

| Phase / increment | State | Gate | QA verdict | Date | Record |
|---|---|---|---|---|---|
| Phase 0 MAPPO notes | done | Gate 0 | PASS WITH NOTES (docs/qa/QA-phase0-2026-11-24.md) | 2026-11-24 | docs/notes/mappo.md |
| Phase 1 audit of old repo | PASS | Gate 1 | PASS WITH NOTES (docs/qa/QA-phase1-2026-11-24-r3.md; earlier FAIL: docs/qa/QA-phase1-2026-11-24.md, docs/qa/QA-phase1-2026-11-24-r2.md) | 2026-11-24 | docs/AUDIT.md |
| Phase 2 environment | PASS | Gate 2 | PASS WITH NOTES (docs/qa/QA-phase2-2026-11-24-r2.md; earlier FAIL: docs/qa/QA-phase2-2026-11-24.md) | 2026-11-24 | sim/, baselines/scripted.py, tests/ |
| Phase 3 beliefs | PASS | Gate 3 | PASS WITH NOTES (docs/qa/QA-phase3-2026-11-24.md) | 2026-11-24 | belief/, tests/test_belief.py, tests/test_observation_content.py |
| Phase 4 baselines, standard task (EXP-001) | PASS | Gate 4 | PASS WITH NOTES, attempt 2 (docs/qa/QA-phase4-gate4-standard-2026-11-28-r2.md; earlier FAIL: docs/qa/QA-phase4-gate4-standard-2026-11-28.md); EXP-005 addendum (B4 at 5e6 steps, B6/B7 seed 4): PASS WITH NOTES (docs/qa/QA-EXP003-004-005-deferred-2026-11-30.md) | 2026-11-28 | experiments/EXP-001-baselines-standard.md, results/exp001/ |
| Phase 4 baselines, hard task | PASS (EXP-004) | Gate 4 part 2 | PASS WITH NOTES, deferred QA of EXP-004 (docs/qa/QA-EXP003-004-005-deferred-2026-11-30.md); notes applied | 2026-11-30 | experiments/EXP-004-hard-task.md, results/exp004/ |
| Phase 5 G1 expected-detection reward (EXP-002) | PASS | G1 gate | PASS WITH NOTES, attempt 2 (docs/qa/QA-G1-2026-11-28-r2.md; earlier FAIL: docs/qa/QA-G1-2026-11-28.md) | 2026-11-28 | experiments/EXP-002-g1-expected-detection.md, results/exp002/ |
| Phase 5 G2 individual difference credit (EXP-003) | inconclusive; not stacked (D-017) | G2 gate | PASS WITH NOTES, deferred QA; no gain, inconclusive by the pre-registered rule, correctly applied (docs/qa/QA-EXP003-004-005-deferred-2026-11-30.md) | 2026-11-28 | experiments/EXP-003-g2-individual-credit.md, results/exp003/ |
| EXP-006 model mismatch (evaluation only) | results recorded | robustness check | PASS WITH NOTES, attempt 2 (docs/qa/QA-EXP006-2026-12-01-r2.md): 14/15 QA mutants caught (M11 design alternative), summary regenerates byte-identically, wording now non-inferiority; earlier FAIL: docs/qa/QA-EXP006-2026-12-01.md | 2026-12-01 | experiments/EXP-006-model-mismatch.md, results/exp006/ |
| EXP-007 private-reports variant + radio gate | PASS (gate: communication matters; +5.07 s is a scripted radio-off penalty, ~1.3–1.6 s information value) | gate | PASS WITH NOTES (docs/qa/QA-EXP007-EXP008-2026-12-01.md) | 2026-12-01 | experiments/EXP-007-private-reports.md, results/exp007/ |
| EXP-008 G1-T time-aligned objective | PASS, keep (−0.48 s vs G1, 4/4) | increment gate | PASS WITH NOTES (docs/qa/QA-EXP007-EXP008-2026-12-01.md) | 2026-12-01 | experiments/EXP-008-g1t-time-aligned.md, results/exp008/ |
| EXP-009 G1-T on the hard task | PASS; inconclusive by rule (+0.38 s [−0.43, +1.21] vs G1 hard, 1/4); not shown to transfer at 2e6 steps | increment follow-up | PASS WITH NOTES (docs/qa/QA-EXP009-EXP010-2026-12-04.md) | 2026-12-04 | experiments/EXP-009-g1t-hard-task.md |
| EXP-010 G1-T ablation (γ = 1 vs time cost) | PASS; one arm explains the gain: the time cost (−0.54 s vs G1, 4/4); γ = 1 alone was worse at 2e6 steps (+1.01 s) | ablation | PASS WITH NOTES (docs/qa/QA-EXP009-EXP010-2026-12-04.md) | 2026-12-04 | experiments/EXP-010-g1t-ablation.md |
| EXP-017 G3 Communication Credit (private variant) | results recorded; DROP by the pre-registered rule | increment gate | PASS WITH NOTES (docs/qa/QA-EXP017-2026-12-06.md) | 2026-12-06 | experiments/EXP-017-g3-comm-credit.md, results/exp017/ |
| S0 scalable-teams infrastructure (branch feat/scalable-teams) | PASS | Gate S0 | PASS WITH NOTES, attempt 2 (docs/qa/QA-S0-scalable-teams-2026-12-05-r2.md; earlier FAIL: docs/qa/QA-S0-scalable-teams-2026-12-05.md) | 2026-12-05 | docs/SCALABLE_TEAMS_PLAN.md, tests/test_scalable_teams.py, results/s0/ |
| EXP-011 ID-free actor + team-size transfer (S1a) | results recorded: Gate 1 non-inferior (+0.09 s [−0.27, +0.44] vs G1-T, margin +0.5); transfers zero-shot at 2, 4, 5, 6 drones (−5.5 to −7.5 s vs best heuristic, 4/4) | increment gate | PASS WITH NOTES, attempt 1 (docs/qa/QA-EXP011-2026-12-06.md) | 2026-12-06 | experiments/EXP-011-id-free-actor-transfer.md, results/exp011/ |
| Gate S2: map size, size-free networks, fine-tuning (EXP-012 infrastructure, D-027) | PASS | Gate S2 | PASS WITH NOTES, attempt 3 (docs/qa/QA-S2-map-size-2026-12-06-r3.md; earlier FAIL: docs/qa/QA-S2-map-size-2026-12-06.md, docs/qa/QA-S2-map-size-2026-12-06-r2.md) | 2026-12-06 | docs/SCALABLE_TEAMS_PLAN.md, tests/test_map_size.py, results/s2/ |
| EXP-012 scaled transfer (team and map grow together; S, zero-shot Z, fine-tune F) | results recorded: Gate S not met (+0.34 s [−0.08, +0.77]); H2, H3 transfer at 4/48, 5/54, 6/60 (−9.1 to −10.7 s vs best heuristic, 4/4); H4 fine-tune gain at 54 and 60 m on validation (54 m withdrawn on test, EXP-015) | increment gate | PASS WITH NOTES, attempt 1 (docs/qa/QA-EXP012-2026-12-06.md) | 2026-12-06 | experiments/EXP-012-scaled-transfer.md, results/exp012/ |
| Gate B: EXP-014 rung baselines (re-tuned CEM Lookahead, vanilla MAPPO b4_sf; D-030) | PASS | Gate B | PASS WITH NOTES, attempt 2 (docs/qa/QA-B-rung-baselines-2026-12-06-r2.md; earlier FAIL: docs/qa/QA-B-rung-baselines-2026-12-06.md) | 2026-12-06 | experiments/EXP-014-rung-baselines.md, tests/test_rung_baselines.py |
| EXP-014 rung baselines (F vs vanilla MAPPO b4_sf and re-tuned CEM at 4/48, 5/54, 6/60; D-030, D-031) | results recorded: F better than B4 at all rungs (−3.1 to −4.3 s, 4/4); F better than CEM at 4/48 on validation (−0.84 [−1.45, −0.24]; withdrawn on test, EXP-015); no difference shown at 5/54, 6/60 | increment gate | PASS WITH NOTES, attempt 1 (docs/qa/QA-EXP014-2026-12-07.md) | 2026-12-07 | experiments/EXP-014-rung-baselines.md, results/exp014/ |
| Gate T: EXP-015 test-split confirmation + radio analysis (D-032) | PASS | Gate T | PASS WITH NOTES, attempt 2 (docs/qa/QA-T-test-confirmation-2026-12-07-r2.md; attempt 1 FAIL: docs/qa/QA-T-test-confirmation-2026-12-07.md): blockers 1-3 resolved; --eval-commit probes all refused; suite only the 6 D-025 goldens fail; notes: 3 wiring mutants (E08/E11/E12) uncovered by tests, 'clean E' to be verified at EXP-015 QA; test_fast evaluations at commit E may start | 2026-12-07 | experiments/EXP-015-test-confirmation.md, experiments/exp015_radio.py, eval/ledger.py, tests/test_exp015.py |
| EXP-015 test-split confirmation + radio analysis (D-032) | results recorded: 13 of 15 validation decisions confirmed on test_fast; withdrawn: H4 gain at 5/54, F better than CEM at 4/48; HR2 (F's edge depends on communication) at all rungs; HR1 CEM faster without radio at 5/54, 6/60 | increment gate | PASS WITH NOTES, attempt 1 (docs/qa/QA-EXP015-2026-12-07.md): all 12 analyses reproduce; 84 headers at E, git_diff_sha256 = ledger-only; ledger once per method; notes: no 'on par' wording, CRLF policy hash, withdrawn claims in STATUS rows | 2026-12-07 | experiments/EXP-015-test-confirmation.md, results/exp015/ |
| Phase 4 EXP-001 pre-run readiness | PASS | pre-run check | PASS WITH NOTES (docs/qa/QA-phase4-exp001-prerun-2026-11-27-r2.md; earlier FAIL: docs/qa/QA-phase4-exp001-prerun-2026-11-27.md) | 2026-11-27 | experiments/EXP-001-baselines-standard.md, runs/smoke_e2e |

## Session log

### 2026-12-07 — EXP-014 results
- **Run:** CEM re-tuned locally at 44f8a11 (60 m log at 07e5a6e, docs-only), weights committed in 7b3cd9c before validation; B4 seeds 0–3 at each rung on Modal at 44f8a11 (12 runs, all exit 0, about $8.47). Input checks pass.
- **Result (sampled):** F − B4 −3.14 / −4.07 / −4.27 s, F better at all three rungs; F − CEM −0.84 [−1.45, −0.24] (F better at 4/48), −0.43 [−0.98, +0.09], −0.10 [−0.63, +0.42] (no difference shown). Mode gives the same decisions. CEM tuning helped (training missions 13.32→12.90, 15.02→13.05, 16.09→13.12); band shift and fallback active in 0 validation missions. Post hoc: without radio, CEM is faster than F at 54 and 60 m; no difference at 48 m.
- **EXP-014 QA: PASS WITH NOTES** (attempt 1, docs/qa/QA-EXP014-2026-12-07.md); notes 1–8 applied (no "matches CEM" claim, post-hoc no-radio wording, trends untested, CEM descriptive script, Bonferroni, B4 clip fraction).
- **Next:** user's decision (longer F fine-tune at 54/60 m, no-radio analysis, or test-split confirmation with permission). About $3.7 of $30 left.
- **User (D-032):** B (pre-registered no-radio comparison), then A (test-split confirmation), then E (push as aliyassine22 and open a PR). EXP-015 pre-registered (test_fast, local, $0); ledger key now per checkpoint/policy and deployment (`ledger.method_key`); `--split` in exp012_transfer/exp014_baselines (validation outputs byte-identical); `experiments/exp015_radio.py`; tests/test_exp015.py. Suite: only the 6 D-025 goldens fail; equivalence 46/46 identical (results/exp015/equivalence_head_gate_t.json).
- **Gate T QA attempt 1: FAIL** (docs/qa/QA-T-test-confirmation-2026-12-07.md): H4 compare refused evaluations at a later commit; M11/M13 seed-rule mutants survived; interrupted-run rule contradicted the ledger. **Fixed:** `compare --eval-commit` (tested) in the H4 commands; mirror tests (M11, M13, M20, M21 re-inserted: caught); interrupted-run rule; split checks also check mission-id range; evaluation commit and ledger stated; D-033. Dry run of all 12 analysis commands on a synthetic test_fast fixture OK; validation outputs byte-identical; suite only the 6 D-025 goldens fail. **Next:** Gate T QA attempt 2.
- **Gate T QA attempt 2: PASS WITH NOTES** (docs/qa/QA-T-test-confirmation-2026-12-07-r2.md). Notes 1–2 (tests for the --eval-commit wiring, split upper bound) are test/code-only and are owed after EXP-015 so that the evaluation commit E stays docs-only against d1239ea; note 3 (clean E, every test header at E, git status before each evaluation) is checked at EXP-015 QA. **Next:** this commit is E; test_fast evaluations at E (scripted, then learned), local, DRONE_EVAL_LEDGER unset.
- **EXP-015 run (test_fast, at E = f2566c3, local, $0):** 84 evaluations, ledger 84 start + 84 done, no reuse. Confirmed: H2/H3 at all rungs, H4 at 6/60 (and no gain at 4/48), F better than B4 at all rungs, F vs CEM no difference at 5/54 and 6/60. Not confirmed: H4 gain at 5/54 (−0.56 [−1.11, +0.04]) and F better than CEM at 4/48 (−0.62 [−1.38, +0.14]). B: HR2 depends on communication at all rungs (+1.15 to +1.20, 4/4); HR1 CEM faster without radio at 5/54, 6/60. **Next:** EXP-015 QA, then push and PR.
- **EXP-015 QA: PASS WITH NOTES** (attempt 1, docs/qa/QA-EXP015-2026-12-07.md); notes 1–6 applied (wording, CRLF policy hash, ledger hash, withdrawn claims marked). Gate T notes 1–2 tests added (tests only). **Next:** push as aliyassine22 and open the PR (D-032 E).

### 2026-12-06 — EXP-011 results (awaiting QA)
- **Run (Modal, commit 61791fc):** g1t_noid, and re-trained parents g1t and g1 (deviation: the EXP-008/002 runs are not on this Modal account), seeds 0–3; transfer evaluations at 2/4/5/6 drones (sampled + mode); scripted references at 2–6 drones. The 3-drone scripted job's local client lost its Modal heartbeat, but all six policies had finished on the volume; they reproduce EXP-001 exactly.
- **Result:** Gate 1 non-inferior (sampled +0.087 [−0.269, +0.441]; mode +0.002 [−0.406, +0.416]); g1t_noid − g1 −0.30 s (4/4, interval crosses 0); H2 transfers at all four sizes in both action rules. Descriptive: duplicate rate rises away from the trained size (0.028 at 3, 0.134 at 4, 0.179 at 6). Cost about $8.6 of $30.
- **User:** EXP-013 is not a priority (D-026): order is owed S0 tests, EXP-012, S2.
- **EXP-011 QA: PASS WITH NOTES** (attempt 1, docs/qa/QA-EXP011-2026-12-06.md); notes 1, 3, 5, 6, 8 applied. Note 2: G1-T re-trained at 61791fc vs G1 is −0.39 s [−0.82, +0.05] (sampled), short of the claim rule EXP-008 met; the G1-T gain should be read as about 0.4 s and not robust at 4 seeds (owed to EXP-008 and the paper).
- **Owed tests added (tests only, no package code changed):** PPO policy/entropy terms and KL/clip/entropy diagnostics at 5 drones against an independent reference, unweighted and survival-weighted (Gate S0 note 4, M03–M05); private-report delivery to the right viewer at 5 drones (M07); per-viewer resampling at 5 drones independent of the other drones (note 5); exp011_descriptive table (EXP-011 note 7). Each QA mutant M03, M04, M05 (KL, clip), M07 re-inserted by hand is caught.
- **User (side chat, D-027): EXP-012 replaced** by scaled transfer (team and map grow together; S2 absorbed). The mixed-team-size implementation was stopped before any commit or run and kept on local branch `shelved/mixed-team-sizes` (7a9aa59).
- **Gate S2 infrastructure (map size, size-free networks, fine-tuning):** spec fixed before code (docs/SCALABLE_TEAMS_PLAN.md, 42586b6); `sim/arena.py`, size threaded through scenario/radio/env/beliefs/render/scripted/eval/compare; `net.size_free` (SizeFreeActor/Critic); `init_from` + `actor_freeze_updates`; Modal `run_rung` and size-aware `--transfer`; tests/test_map_size.py (44 tests). Same-machine equivalence 46/46 identical (results/s2/, base 42586b6); g1t_noid fingerprint at 61791fc reproduced (registered as a `--parent-commit` for Gate S).
- **EXP-012 pilots (Modal, seed 900, 10 updates):** healthy at every rung; 9.7 / 20 / 35 / 49 s per update at 42 / 48 / 54 / 60 m; cost $0.28. Full plan estimate about $20 of about $21. **User:** drop X (D-028) and the scratch control C (D-029); EXP-012 = S, Z, F, about $8.5–9.
- **Gate S2 QA attempt 1: FAIL** (docs/qa/QA-S2-map-size-2026-12-06.md): code correct, no leakage, equivalence 46/46 + QA's own 28/28; blocking: 14 of 29 mutants survived, compare's EXP-012 label exemption too broad, pre-registration ambiguous. **Fixed:** a test per surviving mutant (M03, M08, M10–M12, M16, M18, M23 re-inserted: all caught); `compare.check_exp012_run`; `experiments/exp012_transfer.py`; EXP-012 rules rewritten (H1–H4, interval types, commands, multiple comparisons); VecSearch refuses non-standard tasks at other sizes; headers record `particles_used`.
- **Gate S2 QA attempt 2: FAIL** (docs/qa/QA-S2-map-size-2026-12-06-r2.md): equivalence 46/46 re-run by QA, all attempt-1 mutants caught, exp012_transfer reproduces EXP-011's 4-drone table exactly; blocking: (1) nothing tied a fine-tune to its source seed, (2) the H4 command lacked `--policies` (no B3 at the rungs), (3) compare's EXP-012 check untested where it is called. **Fixed:** `compare.check_finetune_sources` and the same check in `exp012_transfer`; H4 command corrected; end-to-end compare.load tests; notes M27 and N11 tested. Only eval/, experiments/ and tests changed (no equivalence re-run needed).
- **Gate S2 QA attempt 3: PASS WITH NOTES** (docs/qa/QA-S2-map-size-2026-12-06-r3.md): suite 432 (only the 6 D-025 goldens fail), 26/27 mutants caught, dry runs of Gate S and H4 OK. Notes 1–3 applied before any EXP-012 result: exp012_transfer uses the seed mean (N12 test), checks the zero-shot copy against the source run's done.json and the fine-tune config (budget, warm-up, rung, flags). The user agreed the run plan (S, Z, F; about $8.5–9) in chat.
- **Next:** EXP-012 runs on Modal at one commit: S, then Gate S, Z and F; analysis; EXP-012 QA.

### 2026-12-05 — Scalable teams, S0 started
- **User:** agreed the scalable-teams plan with its defaults (D-021 to D-023) and $30 of new Modal credit (D-024). Branch `feat/scalable-teams` from `e89ba02`; nothing new was pushed to `origin/main` (test-split work not pushed yet).
- **Changed (61c188d):** team size as a parameter (sim/team.py; scenario, radio, env, beliefs), `algos/scalable.py` (flags `actor.no_drone_id`, `critic.pooled`), `--drones` in rl_eval/scripted_eval, compare and ledger record the team size, Modal `--transfer`; EXP-011 pre-registered; literature review in docs/notes.
- **Run:** tests/test_scalable_teams.py 39 pass. Full suite: the same 6 golden-fingerprint tests fail as on the untouched base commit e89ba02 on this machine (CPU floating-point differences in training losses; rollouts identical), nothing else. Same-machine base-vs-branch equivalence (experiments/s0_equivalence.py): 46/46 fingerprints identical (training of B4-B7, G1, G1-T, G2, hard, private; scripted references on 5 variants; actor evaluation).
- **Gate S0 attempt 1: FAIL** (docs/qa/QA-S0-scalable-teams-2026-12-05.md). The 3-drone code is unchanged (QA's own differential check 87/87, plus 46/46). Blocking: (1) transfer evaluations did not copy done.json, so the checkpoint check never ran; (2) no test of 5-drone beliefs with real deliveries (a dedup-key mutant survived); (3) the H2 rule tests could not fail; (4) the 6 golden tests fail.
- **Fixed:** done.json copied and required; oracle belief test at 5 drones with scattered/burst25/reliable; H2 tests with an interval crossing 0, a worse seed and a missing done.json (all QA mutants now caught); pre-registration corrected before any run (H2 reference = best of B1/B2/B2r; g1t_noid − g1 reported; start wording). Modal scripts use the shared git directory (worktrees).
- **Golden tests in a clean environment (option a):** Modal CPU, Python 3.12, numpy 1.26.3, scipy 1.13.1, torch 2.5.1+cpu (cloud/modal_goldens.py): the same 6 fail at e89ba02 and at the branch. They do not reproduce anywhere available now.
- **PowerShell retry (user's suggestion):** the same 6 fail with identical numbers, so the shell is not the cause; torch CPU-kernel settings (AVX2/default) do not change it either.
- **User decision D-025:** the golden fingerprints are machine-specific (two collaborators, separate laptops; most likely recorded on the other one); they are ignored on this laptop. Gate S0 attempt 2 uses the same-machine equivalence plus the rest of the suite.
- **Gate S0 attempt 2: PASS WITH NOTES** (docs/qa/QA-S0-scalable-teams-2026-12-05-r2.md): suite 363 pass + the 6 D-025 goldens; equivalence 46/46 at 0691017; all attempt-1 mutants caught. Notes 2 (record wording, g1t_noid − g1 command) and 3 (seed guard in exp011_transfer) applied before any EXP-011 result; notes 4–5 (PPO/KL normalisation tests at n ≠ 3, private-variant test at n ≠ 3, 5-drone resampling test) owed before EXP-012.
- **Next:** EXP-011 pilot, then the EXP-011 runs.

### 2026-11-24 — Phase 0
- **Changed:** wrote `docs/notes/mappo.md` and `docs/OPEN_QUESTIONS.md` (OQ-1 to OQ-5). No project code.
- **Run:** read the five sources in guide §3.1 (PPO from PDF text; the other four via reading agents, see notes §6). A throwaway script outside the repo checked the worked GAE example, the clip gradient table and the G1 return identity for one fixed `q` sequence.
- **Result:** the three checks agreed with the notes. QA has not reviewed anything yet.
- **Next:** Gate 0 QA review. Phase 1 must not start before PASS.
- **Open questions:** OQ-1 to OQ-5, all with provisional choices; none blocks Gate 0.

### 2026-11-24 — Gate 0 review
- **Result:** independent QA returned PASS WITH NOTES, no blocking issues (docs/qa/QA-phase0-2026-11-24.md).
- **Changed:** recorded QA notes 1, 3 and 4 as OQ-6 to OQ-8. `docs/notes/mappo.md` is unchanged since review; the fixes for notes 1, 2 and 3 in it are still to be applied.
- **Next:** Phase 1 audit may start. Human decisions needed: OQ-6 and OQ-7 before their increments, OQ-5 before Phase 4.

### 2026-11-24 — Phase 1
- **User input:** guide v1.1 (resolves OQ-1 to OQ-5) and CLAUDE.md now authorize autonomous gates; the user said all open questions are taken into consideration. `docs/OPEN_QUESTIONS.md` was emptied by the user. OQ-6, OQ-7 and OQ-8 are not in guide §15 and remain in the Gate 0 QA report (notes 1, 3 and 4) as still unanswered in the guide; they matter at G1, G2 and Phase 4.
- **Changed:** `docs/AUDIT.md`; OQ-9 added. Cloned old repo at 3f66910 into `third_party/old-repo` (ignored); added ignore lines to `.gitignore` (third_party, .venv, __pycache__, *.pyc, runs); created `.venv` (system site packages) and started installing pybullet, pettingzoo, gymnasium.
- **Run:** old `Worlds` and `radio_trace` directly (RNG order, trace counts, reward on detect/crash/both, crash bounds, team leakage, same-step delivery) and recomputed the four targets and the bootstrap from the stored CSVs. Not run: the PyBullet reproduction itself (Phase 4).
- **Result:** guide facts confirmed except D1 (old actors do not receive `w.team`) and D2 (bursts can coincide); D3 to D7 are missing or imprecise points. OQ-3 is confirmed against the old `step`.
- **Next:** Gate 1 QA. `docs/` is git-ignored by the user's `.gitignore`, so docs are not in commits; there is no git remote, so nothing can be pushed.

### 2026-11-24 — Gate 1 review, attempt 1
- **Result:** QA FAIL (docs/qa/QA-phase1-2026-11-24.md) with two blocking errors by the implementer: six `bullet_flight.py` line citations were off by 57 (taken from a concatenated listing), and the closing note of AUDIT section 5 on `off` versus `reliable` was false. QA re-ran the old PyBullet evaluation itself: all 1200 rows match the stored CSVs under NumPy 1.26.3 and 2.5.4.
- **Changed:** fixed those two only; checked every citation's line range and the new figures against the files. QA's non-blocking notes are still to be folded in after PASS.
- **Next:** re-review (FAIL count 1 of 3).

### 2026-11-24 — Gate 1 review, attempt 2
- **Result:** QA FAIL (docs/qa/QA-phase1-2026-11-24-r2.md): wrong path for LITERATURE_EXPERIMENT.md, an incomplete "exhaustive" grep claim (`experiment.py:75` missed), and a false "only needed for retraining". No wrong number, physics, RNG, radio, reward or policy fact.
- **Changed:** those three, plus one sentence on line 68 whose attribution of FUTURE_AGENTS.md's "current policy" was wrong (found by the implementer while editing that line).
- **Next:** re-review (FAIL count 2 of 3). A third FAIL means stop and ask the user.

### 2026-11-24 — Gate 1 review, attempt 3: PASS WITH NOTES
- **Result:** docs/qa/QA-phase1-2026-11-24-r3.md; no blocking issues. Phase 1 marked PASS.
- **Changed:** QA notes 1, 2, 4, 5 folded into AUDIT section 6; the other open notes are listed in docs/OPEN_QUESTIONS.md.
- **Next:** Phase 2. Nothing pushed (no remote); docs/ is not tracked by git.

### 2026-11-24 — Phase 2
- **Changed:** `sim/` (constants, scenario, radio, env_core, env_pz, physics), `baselines/scripted.py` (B1, B2), `eval/splits.py`, `tests/`, `pyproject.toml`, `docs/PRIOR_RESULTS.md`, `docs/reproduction_targets/`. `ENV_VERSION = 1.0`.
- **Run:** `pytest` on the venv (Python 3.12.4, NumPy 1.26.3); equivalence on 200 fast missions (seeds 10000000 to 10000199, radio `RADIOS[seed % 5]`) for sweep, greedy, radio-aware greedy and random actions, comparing about 17 arrays and the delivered-record events for exact equality after every step; a 5-mission, 20-step PyBullet comparison; 19 hand mutations of the code.
- **Result:** all tests pass; no mismatch; all 19 mutations are caught (the first attempt missed the 0.3 m altitude threshold and the late-delivery test had been skipped; both fixed).
- **Interpretations:** `comm_action=True` raises until G3; the PettingZoo wrapper treats step 100 as truncation; `event_radio` only adds received records to the observation (OQ-9); the old `evicted_unseen` statistic and the replay-viewer visuals are not ported. CEM and fixed-scan ports are left to Phase 4 as the guide assigns B3 there.
- **Next:** Gate 2 QA.

### 2026-11-24 — session restart
- The user removed `docs` from `.gitignore`; docs are now tracked and committed. Still no git remote, so nothing is pushed.
- The Gate 2 QA review was interrupted by the session end before it wrote a report; it is being resumed. Phase 2 stays "awaiting QA".
- Compute: the user set a $7 Modal budget (docs/COMPUTE.md). No Modal sign-in is present yet and nothing has been launched.

### 2026-11-24 — Gate 2 review, attempt 1
- **Result:** QA FAIL (docs/qa/QA-phase2-2026-11-24.md). No defect in the environment code: 175,932 old-versus-new array comparisons, 0 mismatches. Two test problems: the time-limit test was vacuous (the mission crashed at step 16), and the leakage tests missed leaks between drones. The implementer's 19 of 19 mutation result did not cover either.
- **Changed:** the two blocking issues only. Tests rewritten (82 pass, 0 skipped); the `observe()` docstring states that `received` is not indexed by drone. No logic in `sim/` changed; `ENV_VERSION` stays 1.0. Twelve mutants, including every one named as blocking, are caught in a scratch copy.
- **Next:** re-review (FAIL count 1 of 3). QA notes 1 to 8 stay open and are logged as follow-ups after PASS.

### 2026-11-24 — Gate 2 review, attempt 2: PASS WITH NOTES
- **Result:** docs/qa/QA-phase2-2026-11-24-r2.md, no blocking issues. Phase 2 marked PASS. QA: 107 of 149 further mutants caught.
- **Changed:** follow-ups logged in docs/OPEN_QUESTIONS.md. Branch phase-3-beliefs.
- **Compute:** Modal signed in by the user; a CPU smoke test ran (docs/COMPUTE.md).
- **Next:** QA's observation-content tests first, then Phase 3.

### 2026-11-24 — Phase 3
- **Changed:** `belief/particles.py`, `belief/render.py`, `tests/test_belief.py`, `tests/test_observation_content.py` (Gate 2 follow-ups), scipy added to dependencies. Branch phase-3-beliefs.
- **Run:** full suite (104 tests before the last 3 were added, then the belief file again: 20 passed without calibration); 35 mutants in a scratch copy, all caught after adding tests for five initial survivors (exact miss factor, edge clamp twice, critic time and position).
- **Calibration:** test seeds 10620000-10624999 (not looked at before): 3724 detections, 3782.1 predicted, z = -0.98. Development runs: 10500000-10504999 z = 1.41, 10610000-10614999 z = 0.89, and a separate 20000-mission check (seeds 10700000-10719999, rule fixed beforehand) 15614 detections, 15632.9 predicted, z = -0.16.
- **What went wrong on the way:** (1) the first design resampled a particle set shared by all viewers, which would have leaked privileged data into actor inputs; found by the implementer before testing, redesigned per viewer (OQ-10). (2) Literal prior weighting resampled 37% of missions at t <= 1 (OQ-13). (3) An extra binned calibration check failed at z = 2.75 in one bin; diagnosis (32768 particles, independent binning) showed it was selection on the noisy estimate being binned, not bias. The check now bins by an independent particle set; it was run once on fresh seeds. (4) Two test guards were meaningless as first written and were replaced.
- **Resampling:** 949 events on 5000 missions with greedy (333 missions, 6.7%), none at t <= 1.
- **Speed (RTX 3050 Ti, 256 missions, 100 steps):** update and q_t 0.61 s, rendering 0.35 s; CPU 3.4 s and 1.9 s.
- **Next:** Gate 3 QA.

### 2026-11-24 — Gate 3 review: PASS WITH NOTES
- **Result:** docs/qa/QA-phase3-2026-11-24.md, no blocking issues and no leak path. Phase 3 marked PASS.
- **Correction (QA):** the Phase 3 entry above overstates the binned-calibration diagnosis. Selection explains part of the z = 2.75 bin (2.75 becomes 1.82 in QA's recomputation); the rest is ordinary sampling variation. The belief itself is unbiased in QA's exact-filter comparison.
- **Changed:** QA notes 1 and 2 closed with `tests/test_belief_reference.py` and additions to `tests/test_observation_content.py`; docstring reference fixed.
- **Waiting for the user before the full-budget RL runs:** acknowledgement of OQ-10, OQ-11 and OQ-12 (they define the inputs of B4 to B7), and an answer to the B6 termination question (Gate 0 note 4). Not waiting: porting B1 to B3, MAPPO code and local pilots.

### 2026-11-24 — Phase 4, part 1 (in progress)
- **Changed:** `baselines/cem_policies.py` and weights (B3 ports), `eval/run_matrix.py`, `eval/reproduce_legacy.py`, `eval/bootstrap.py`, `eval/rl_eval.py`, `algos/` (GAE, networks, MAPPO, IPPO, potential shaping, COMA-style counterfactual, train CLI), `configs/`, the `hard` difficulty (scan radius 2.4 m, report sigma 9.0; the optional second target is not implemented), tests for all of them.
- **Run:** PyBullet reproduction of the four literature targets on seeds 2520000 to 2520299: all 1200 per-mission rows equal the stored ones (lookahead 286, miss-likelihood 289, transit 284, fixed 274 of 300; times 14.493, 14.822, 14.555, 19.640 s; 0 crashes). Gate 4 asks for within 3 detections and 0.3 s. B3 ports also match the old policies step by step on 100 fast missions.
- **Bugs of the implementer found and fixed on the way:** learning-rate progress was computed after the rollout (a short budget trained at rate 0); the first pilot used 8192-state chunks, which paged the 4 GiB GPU and took about 110 s per update (now 6.5 s with 1024).
- **Pilot B4 (seed 900, a pilot-only seed, standard task, 2e6 steps, local GPU):** running; result recorded in the next entry. No full run and nothing on Modal has started.
- **Open:** OQ-14 training radio distribution (provisional: uniform over the five conditions per mission), OQ-15 evaluation action rule (mode or sampled; both are reported on validation).
- **Waiting for the user before the full-budget RL runs:** acknowledgement of OQ-10, OQ-11 and OQ-12; B6 termination masking (OQ-8); the compute plan.

### 2026-11-24 — Phase 4, part 2
- **User:** accepted OQ-8, OQ-10, OQ-11, OQ-12 and OQ-17 as provisional. Modal may be used within the $7 budget (docs/COMPUTE.md).
- **Found and fixed:** the first B4 pilot ignored its belief input (scale); networks now apply log1p(196 p) to belief channels.
- **Running:** experiments/EXP-000 (five candidates, seed 900, local GPU, plan committed beforehand).

### 2026-11-25 — Phase 4, part 3
- **User:** stop running other experiments after the current one (EXP-000 seed 901) finishes.
- **EXP-000:** seed 900 done and recorded (commit 21b516e); the pre-set rule provisionally selects B, with a tie it did not cover and a Gate 4 clip-fraction conflict on record. Seed 901: B and A done, E still running when this was written. No full baseline run has started.
- **EXP-000 seed 901 finished** (B 22.75 s, A 24.21 s, E 21.56 s, sampled) and recorded. Nothing is running; the hold is in effect. Decision B or E is with the user.

### 2026-11-27 — Phase 4, part 4: EXP-001 preparation
- **User:** chose setting E (D-001), standard task first, Colab with Google Drive outputs. Hold lifted for EXP-001 only.
- **Changed:** EXP-001 pre-registered (experiments/EXP-001-baselines-standard.md); docs/DECISIONS.md created; base.yaml now uses E. Evaluation rule OQ-15 fixed before results: sampled primary, mode secondary (D-004, provisional).
- **In progress:** evaluation integrity fixes (direction-aware two-level bootstrap, per-mission outputs, explicit action mode, no checkpoint fallback, test-split ledger), run provenance (manifests, exact resume), Colab run queue notebook; independent review of B4–B7 learning code and leakage.
- **Done (pre-run):** direction-aware two-level bootstrap, per-mission npz, required action rule, no checkpoint fallback, test ledger (commits 9920b7d..3399393); manifests, write-once config, exact resume (bit-identical, CPU), snapshots, done.json, grad-norm logging (fff7262..91d3f35); run queue and Colab notebook 02 (1040dcb, 668d24a, d55d37e); B7 fix D-006 (f5c0a9e); ledger on the run root (0ee197b).
- **Validator (independent):** no leakage (perturbation tests on target, drift, global belief, links), train/eval actor inputs bit-identical, GAE checked against a naive loop for all methods; found the B7 instability fixed by D-006.
- **Smoke (CPU, 2 seeds x 4 methods, 1500 steps, 4 validation missions):** 26/26 queue steps ok; B7 KL at update 1 now 0.007-0.008 (was 0.22). Not a result.
- **Next:** QA pre-run check; then the user launches notebook 02 on Colab.

### 2026-11-27 — Pre-run QA
- **Result:** attempt 1 FAIL (token written to .git on Colab; no code pin), fixed in d53902e, 3b11ef0, b5b9b37, f4bf5c9; attempt 2 PASS WITH NOTES. 240 tests pass; QA caught 20/20 mutants.
- **Next:** user runs notebook 02 on Colab, SMOKE=True first (live check of GitHub auth), then the full queue into the Drive root `exp001`. Any later code commit needs a new Drive root.

### 2026-11-28 — EXP-001 results
- **Run:** 18 Colab runs finished (B4/B5 seeds 0–4, B6/B7 seeds 0–3); Colab GPU quota ran out during B6 seed 4. Two Modal launches of the missing runs were stopped by the user (account switch, then the 4-seed decision); no result from them is used.
- **Changed:** D-008 (seeds 0–3), D-009 (Gate 4 for the standard task first); EXP-001 Results, Interpretation, Decision; `results/exp001/` (comparison tables for sampled and mode actions); `cloud/modal_exp001.py` (Modal runner that checks out the pinned commit; not used for any result).
- **Result:** B4 22.37 ± 1.31 s, B5 22.55, B6 23.10, B7 22.20; no difference vs B4 has an interval excluding zero. CEM 14.0–14.9 s. All Gate 4 diagnostics pass.
- **Next:** Gate 4 QA; on PASS, G1 (expected-detection reward) on branch feat/g1-expected-detection with B4 as parent.

### 2026-11-28 — G1 (EXP-002)
- **Changed:** branch feat/g1-expected-detection. Flag `reward.expected_detection` (env `terminate_on_detection`, `expected_detection_terms`, survival-weighted losses D-011, survival-weighted budget D-012). Compare allows `flags` to differ and `--parent-commit`. Tests: flag-off B4 bit-identity (golden from b3bd823), terms, 5-step GAE, env, calibration, weights, budget, CLI.
- **Run:** pilot (seed 900, 10 updates); full seeds 0–3 on Modal T4 (about $2.49); compute-matched snapshot evaluation at update 70.
- **Result:** G1 13.05 s / 0.957 vs B4 22.37 s / 0.749; claim holds; keep.
- **Next:** G1 QA; then G2.

### 2026-11-29 to 2026-12-03: hard task, robustness, G1-T, private reports
- **Run (Modal):** EXP-004 hard task (B4–B7, G1, scripted); EXP-005 B4 at 5e6 and B6/B7 seed 4; EXP-006 model mismatch (evaluation only); EXP-007 private-reports gate (scripted); EXP-008 G1-T. About $14 in total; about $22 of $25 spent.
- **Results:**
  - EXP-004: G1 26.33 s vs B4 36.37 s (−10.05 s, 4/4); G1 indistinguishable from CEM in capped time; B4 does not beat Sweep (hypothesis: undertrained, noise-limited); communication cannot be shown to matter.
  - EXP-005: B4 at 5e6 reaches 20.22 s (one seed), still about 7 s behind G1.
  - EXP-006: G1 non-inferior to the best CEM in all 4 mismatches; better under 2× drift.
  - EXP-007: radio off costs the scripted policies +5.07 s (information value about 1.3–1.6 s).
  - EXP-008: G1-T 12.56 s, −0.48 s vs G1, 4/4; the gain is mid-range, not the far tail as predicted.
- **QA:** all PASS WITH NOTES (EXP-006 after one FAIL fixed: tests, wording, generated summary); notes applied.
- **Infrastructure:** private-reports variant merged with the mismatch variants (combined Difficulty); .gitattributes marks PDFs binary (Git for Windows astextplain hung `git diff`, which blocked provenance); Modal launches are one app per batch (app-create rate limit).
- **Paper:** updated with G1-T, hard task, 5e6, mismatch and private-reports results.

