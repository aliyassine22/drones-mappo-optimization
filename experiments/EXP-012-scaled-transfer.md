# EXP-012: transfer of a 3-drone policy to larger teams on larger maps (scalable teams)

- Date / author: 2026-12-06, implementation agent. **Draft pre-registration**, written before any EXP-012 code, pilot, run or evaluation. Final when the infrastructure gate (size-free network + map size) passes QA; later changes are recorded deviations.
- Replaces the earlier mixed-team-size draft (D-027, user: "Yes, replace it"). Absorbs stage S2.
- Branch `feat/scalable-teams`. Base objective G1-T (D-022). Parent evidence: EXP-011 (ID-free actor transfers across team size on the 42 m map).

## Question
Does a policy trained with **3 drones on the 42 m map** transfer when the team and the map grow together, (a) zero-shot and (b) after a short fine-tune, compared with the scripted references at each size? Training each size from scratch is an additional observation, not the aim.

## Why a new source policy
The EXP-011 actor flattens the 14 × 14 grid into a fixed-size layer, so it cannot read a larger map. The source policy is the same ID-free G1-T actor made **fully convolutional with pooling** (any grid size), with the pooled critic (any team size; made map-size-free in the same way).

## Size ladder (constant area per drone, 3 m cells)
| drones | map side | grid | area per drone vs original |
|---|---|---|---|
| 3 (source) | 42 m | 14 × 14 | 1.00 |
| 4 | 48 m | 16 × 16 | 0.98 |
| 5 | 54 m | 18 × 18 | 0.99 |
| 6 | 60 m | 20 × 20 | 0.97 |

Scales with the map (fixed before any result): particles ∝ area (all beliefs, global and per drone); belief input rescaling log1p(cells · p) uses the current cell count; time limit ∝ map side; start line and report box scaled to the map. Exact rules: docs/SCALABLE_TEAMS_PLAN.md, section "EXP-012 infrastructure: map size (Gate S2)" (time limits 100/114/129/143 steps, particles 2048/2675/3385/4180, radio loss per link ≈ 25%; drift speed, report noise and sensor unchanged).

## Arms (seeds 0–3, D-010)
| arm | label | what |
|---|---|---|
| S | `g1t_sf` | source: size-free G1-T (`configs/g1t_sf.yaml`: G1-T + `actor.no_drone_id` + `critic.pooled` + `net.size_free`), 3 drones, 42 m, 2e6 survival-weighted joint steps |
| Z | `g1t_sf` (copies under each rung) | S's `final.pt`, unchanged, evaluated at each rung (zero-shot) |
| F | `g1t_sf_ft` | S fine-tuned at each rung (`configs/g1t_sf_ft.yaml`, `--init-from <S seed k>/final.pt`, same seed k): actor, critic and value normaliser from S, fresh optimizer; **3e5 survival-weighted joint steps (15% of a full run)**; actor frozen for the first **5 updates** (critic-only warm-up); learning rate and entropy coefficient schedules restart over the 3e5 steps |
| ~~C~~ | `g1t_sf_scratch` | **not run (D-029, user, 2026-12-06)**: same-budget scratch control; code kept, may run later |
| ~~X~~ | `g1t_sf_x` | **not run (D-028, user, 2026-12-06)**: full scratch run at 6 drones / 60 m; may run later if the budget permits |

Rungs: (3, 42 m) for S; (4, 48), (5, 54), (6, 60) for Z and F. Network weights are the same object in S, Z and F: the size-free networks are used from S's first update; nothing is added or re-initialised for the larger maps (only the input grid grows).

## Evaluation (fixed before any result)
Validation split, all 1000 missions × 5 radio conditions (crossed), fast physics, `final.pt`, batch 100, CUDA T4; **sampled actions primary**, mode secondary (D-004). Metric: **capped time to first detection in seconds**, misses (and crashes) scored at the rung's time limit H × 0.5 s (50, 57, 64.5, 71.5 s); detection rate secondary. Scripted references B1 Sweep, B2 Greedy, B2r Radio-aware Greedy re-run at each rung on the same missions and radios (CEM-tuned B3 refuses other maps). Evaluated checkpoint hashes are checked against `done.json`. Particles per belief scale with the area (2048 at 42 m; header field `particles_used`).

Modal commands (one commit for all): S `modal run cloud/modal_runs.py --exp exp012 --runs g1t_sf:0,g1t_sf:1,g1t_sf:2,g1t_sf:3`; Z and scripted references `--transfer g1t_sf:4@48,5@54,6@60`; F `--rung-runs g1t_sf_ft --rungs 4@48,5@54,6@60`. Local layout: `runs/exp012/g1t_sf/seed<k>` (S), `runs/exp012/n<k>_s<L>/{g1t_sf,g1t_sf_ft,scripted}/…` (Z, F, references).

## Hypotheses and decision rules (pre-registered)
- **H1 (Gate S, source quality at 3 drones / 42 m).** Δ_S = S − g1t_noid (EXP-011 runs, commit 61791fc), capped time, sampled, **two-level bootstrap** (missions within seeds, 10,000 resamples, seed 0): `python -m eval.compare --root runs/exp012/gate_s --methods g1t_noid g1t_sf --seeds 0 1 2 3 --baseline g1t_noid --actions sampled --scripted runs/exp011/scripted --parent-commit 61791fc867073f5e526095a7c2f81a69cb1eff49 --out results/exp012/gate_s_sampled` (run directories copied under one root). **Non-inferior iff the upper end of the 95% interval < +0.5 s.** S changes two things against g1t_noid (pooled critic and size-free networks), so Gate S is a source-quality gate only: it attributes nothing to either change. If it fails, Z and F still run and are reported with that cost.
- **H2 (zero-shot transfer) and H3 (fine-tuned transfer), per rung n ∈ {4@48, 5@54, 6@60}, for Z and for F separately.** Reference R = the scripted policy (of B1, B2, B2r) with the lowest mean capped time over the full split at that rung. Δ = seed-mean learned − R, **mission-level paired bootstrap** of the seed-mean (missions × radios, 10,000 resamples, seed 0), as in EXP-011. **Transfers at that rung iff the 95% interval lies below 0 AND each of the 4 seeds' mean capped time is below R's mean.** Computed by `python -m experiments.exp012_transfer --root runs/exp012 --rungs 4@48 5@54 6@60 --actions sampled --out results/exp012/transfer_sampled.md` (mode: secondary, same command with `--actions mode`). H2/H3 supported iff transfers at all three rungs; partly if at some (reported per rung).
- **H4 (fine-tuning improves on zero-shot), per rung.** Δ_F = F − Z (F seed k starts from S seed k; the two-level bootstrap resamples seeds of each arm independently, not paired by seed index), capped time, sampled, **two-level bootstrap** with eval.compare: `python -m eval.compare --root runs/exp012/n<k>_s<L> --methods g1t_sf g1t_sf_ft --seeds 0 1 2 3 --baseline g1t_sf --actions sampled --scripted runs/exp012/n<k>_s<L>/scripted --policies b1_sweep b2_greedy b2_radio_greedy --out results/exp012/ft_vs_zero_n<k>_s<L>_sampled` (B3 does not exist at the rungs). compare and `experiments/exp012_transfer.py` check that fine-tune seed k's `init_sha256` equals source seed k's `final_sha256`. **Gain iff the 95% interval lies below 0 and all 4 F seeds are below Z's mean over seeds** (eval.compare's definition). Without the scratch control (D-029) a gain cannot be attributed to the 3-drone pre-training: 3e5 steps of training from any start might give it. The record will say so.
- **Multiple comparisons.** 3 rungs × (H2, H3, H4) = 9 per-rung decisions plus Gate S, each with its own pre-registered rule and no correction. Claims are made per rung; an overall "supported" needs all three rungs, which is stricter than any single test. The mode-action results and everything under "Descriptive" make no claims.
- **Notes fixed before results.** F simulates more mission steps than its 3e5 survival-weighted budget (unweighted steps continue after likely detection, D-012), as all G1/G1-T runs do. F's entropy coefficient restarts at 0.01 and decays to 0.001 over 3e5 steps.

**Descriptive (no decision rule):** capped time and detection along the ladder for Z and F; duplicate rate against Sweep at each rung (density reference, EXP-011 QA note 1); per-radio results; training curves of F.

## Budget (estimate after the pilots; D-028, D-029)
S ≈ $3 (4 seeds with evaluation); Z evaluations ≈ $1.5; F (12 short runs with evaluation) ≈ $4; scripted references < $0.5. **About $8.5–9** of the ≈ $21.1 left (D-024).

## Order of work
1. Code: size-free network, map-size parameter, scaling rules, fine-tune entry point, tests (done; Gate S2).
2. Gate S2 QA (attempt 1 FAIL, docs/qa/QA-S2-map-size-2026-12-06.md; fixed), including the same-machine check that the 42 m results are unchanged (D-025).
3. S; Gate S; Z and F; analysis; EXP-012 QA.

## Pilots (not a result)
- 2026-12-06, commit c7ae224, Modal T4, seed 900 (pilot-only), 10 updates, no evaluation: source `g1t_sf` at 3 drones / 42 m (`--runs g1t_sf:900 --stop-after 10 --no-eval`) and `g1t_sf_scratch` at 4/48, 5/54, 6/60 (`--rung-runs g1t_sf_scratch --rungs 4@48,5@54,6@60 --seeds 900 --stop-after 10`). (A first launch at 229c2af failed at import before training: `experiments` not on the container path; fixed in c7ae224.)
- Healthy at every rung: training detection rose to 0.72 (42 m), 0.84 (48), 0.84 (54), 0.83 (60) within 10 updates; KL 0.003–0.009; explained variance 0.89–0.96; no NaN; crash ≤ 0.08. Clip fraction 0.05–0.09 at 42 m, 0.02–0.06 at the larger rungs (below the 0.05 band early in training; watched in the runs).
- **Time per update (T4):** 9.7 s (42 m), about 20 s (48), 35 s (54), 49 s (60). Survival-weighted steps per early update: about 18k (42 m) to 25k (60 m).
- **Cost estimate from the pilots** (T4 $0.84/h): S, 4 seeds, about $3 with evaluation; Z (zero-shot evaluations at 3 rungs × 4 seeds × 2 action rules) about $1.5; F and C (3e5 steps, about 15–25 updates per rung, plus evaluation) about $7.5 together; scripted references under $0.5; **X (2e6 steps at 6 drones / 60 m, about 150–200 updates × 49 s) about $2 per seed, $8 for 4 seeds**. Total **about $20**, against about $21 left (D-024): no margin. Per the budget rule above, the implementer asks the user before the runs (X is the only arm whose seed count could change; it is an additional observation, not a decision rule). Pilot spend $0.28.

## Results
All runs and evaluations at commit **57799cb** (manifests `git_dirty: false`), Modal T4 (training, learned evaluations) and CPU (scripted references). Validation split, 1000 missions × 5 radios, full split. Every evaluated checkpoint's sha256 equals its run's `done.json`; every zero-shot copy's `done.json` equals its source run's; every fine-tune's `init_sha256` equals its source seed's `final_sha256` (checked by experiments/exp012_transfer.py and eval.compare). Raw-file hashes: results/exp012/raw_files_sha256.txt.

**Runs.** S (`g1t_sf`), seeds 0–3: 245–260 updates, all `done.json`; seed 0's container was preempted and resumed from its update-130 checkpoint at the same commit (`manifest_train_1.json`, resumed checkpoint sha recorded). F (`g1t_sf_ft`), 12 runs: 44–46 updates (48, 54 m), 42–43 (60 m), all `done.json`. A first F batch was interrupted when the laptop lost its connection: the 48 m and 54 m runs had completed and been evaluated; the 60 m runs had reached 2–3 updates without a checkpoint (each left a manifest_train.json and 2–3 log rows) and were relaunched (`--detach`) at the same commit with the same seeds; the relaunch started from the source weights and trimmed those log rows, and every file used (final.pt, done.json, logs, evaluations) comes from the relaunch (EXP-012 QA note 3).

**PPO diagnostics.** S: mean KL 0.0027–0.0028, mean clip fraction 0.029–0.031 (below the 0.05 band; the EXP-011 g1t_noid runs had 0.049–0.055), explained variance 0.97–0.98 at the end, final entropy 0.35–0.40 (g1t_noid 0.50–0.53). F: KL 0.0027–0.0049, clip fraction 0.023–0.028, explained variance 0.96–0.98. The low clip fractions are flagged by the Gate 4 band check; no run diverged or produced NaN.

**H1 (Gate S, 3 drones / 42 m)** (results/exp012/gate_s_{sampled,mode}):

| actions | g1t_noid (EXP-011) | S (g1t_sf) | Δ_S = S − g1t_noid [95%, two-level] | upper < +0.5 s? |
|---|---|---|---|---|
| sampled (primary) | 12.687 ± 0.128 | 13.025 ± 0.229 | **+0.338 [−0.083, +0.771]**, 0/4 seeds lower | **no** |
| mode | 12.627 ± 0.250 | 12.989 ± 0.112 | +0.362 [−0.086, +0.799] | no |

**Gate S is not met**: non-inferiority to g1t_noid is not shown. As pre-registered, Z and F were run and every transfer result below carries this cost.

**H2 (zero-shot) and H3 (fine-tuned), sampled primary** (results/exp012/transfer_sampled.md):

| rung | Sweep | Greedy | Radio-aware Greedy | best R | arm | capped s (seed SD) | detection | learned − R [95%, missions] | seeds better | transfers |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 @ 48 m | 29.05 | 22.73 | 21.92 | B2r | Z | 12.83 (0.24) | 0.973 | −9.09 [−10.12, −8.05] | 4/4 | **yes** |
| | | | | | F | 12.60 (0.08) | 0.975 | −9.32 [−10.35, −8.29] | 4/4 | **yes** |
| 5 @ 54 m | 30.70 | 22.79 | 22.69 | B2r | Z | 13.33 (0.35) | 0.982 | −9.35 [−10.47, −8.22] | 4/4 | **yes** |
| | | | | | F | 12.47 (0.19) | 0.986 | −10.22 [−11.35, −9.10] | 4/4 | **yes** |
| 6 @ 60 m | 33.51 | 23.86 | 24.40 | B2 | Z | 14.40 (0.67) | 0.984 | −9.46 [−10.83, −8.15] | 4/4 | **yes** |
| | | | | | F | 13.21 (0.23) | 0.990 | −10.65 [−12.03, −9.36] | 4/4 | **yes** |

Mode actions (results/exp012/transfer_mode.md): Z −9.11, −9.69, −9.04; F −9.43, −10.29, −10.68 s; all intervals below 0, 4/4; transfers at every rung. **H2 and H3 are supported at all three rungs.** Scripted detection 0.80–0.90 (best reference 0.80–0.86) against 0.97–0.99 for Z and F.

**H4 (F − Z), two-level bootstrap** (results/exp012/ft_vs_zero_n<k>_s<L>_{sampled,mode}):

| rung | F − Z sampled [95%] | seeds | gain | F − Z mode [95%] | gain (mode, secondary) |
|---|---|---|---|---|---|
| 4 @ 48 m | −0.228 [−0.620, +0.128] | 4/4 | **no** | −0.319 [−0.639, −0.008] | yes |
| 5 @ 54 m | −0.865 [−1.390, −0.402] | 4/4 | **yes** | −0.604 [−1.115, −0.144] | yes |
| 6 @ 60 m | −1.192 [−1.941, −0.496] | 4/4 | **yes** | −1.640 [−2.417, −0.869] | yes |

**H4 is partly supported** (sampled, decisive): a fine-tuning gain at 54 and 60 m, none shown at 48 m.

**Descriptive** (results/exp012/descriptive_by_rung.md; no decision rule): duplicate rate S 0.048 (3/42); Z 0.077/0.097/0.105 and F 0.071/0.103/0.133 at 48/54/60 m, against Sweep 0.019/0.108/0.056. Radio off − reliable (seed means, no interval): S +0.94 s; Z +1.23/+1.71/+2.95; F +1.53/+1.30/+1.61 s.

**Cost** (runner estimates): S $2.33; F $2.61 (60 m relaunch) + the interrupted first batch (about $3.0–3.2, 214 container-minutes from the run records; not reported by the runner because the client lost its connection; Modal billing is authoritative); Z + scripted references 14.8 min wall, about $0.5–0.8. **EXP-012 total about $9** (pilots $0.28 included), leaving about $12 of the $30 (D-024).

**Analysis commit.** Gate S and the H2/H3 tables were produced at 57799cb; the H4 compares ran at b5aab7f, whose compare changes are a refactor (QA regenerated them byte-identically). The descriptive table came from an inline script; QA re-derived every value with its own script.

## Interpretation
- **Transfer works; the source's quality at 3/42 m is not shown.** A policy trained only with 3 drones on the 42 m map, with networks that read any map, is 9–9.5 s faster than the best untuned scripted policy at 4/48, 5/54 and 6/60 m zero-shot, and detects 0.97–0.98 against 0.80–0.86. At its own size the size-free source is **not shown non-inferior** to the EXP-011 actor (+0.34 s [−0.08, +0.77]; the interval includes 0, so neither a cost nor parity is established; two changes, no attribution). Untested explanations: the actor head (KL and clip fraction about 35–40% lower than g1t_noid's at the same learning rate; the critic's explained variance is as high from about update 20, lower early: 0.43–0.77 vs 0.77–0.83), or plain under-optimisation at the shared learning rate (clip fraction 0.029–0.031, below the Gate 4 band) — a limitation of S.
- **Fine-tuning: a gain at 5/54 m (−0.9 s) and 6/60 m (−1.2 s), none shown at 4/48 m** (sampled). That the gain grows with distance from the training size is an untested trend: the per-rung intervals overlap, distance is confounded with team size and map, and capped times at different rungs use different caps (57, 64.5, 71.5 s), so Z's 12.8 → 13.3 → 14.4 s is not a like-for-like degradation. Without the scratch control (D-029) the F − Z gain **cannot be attributed to the 3-drone pre-training**: 3e5 steps of training at the rung from any start might give it.
- The descriptive radio pattern (radio off − reliable) is not consistent across rungs: at 60 m F is below Z (+1.61 vs +2.95 s), at 48 m above (+1.53 vs +1.23 s); seed-mean differences without intervals. Sweep's duplicate rate (0.019 / 0.108 / 0.056) is a weak density reference.
- The scripted references here are untuned heuristics (the CEM-tuned B3 policies exist only for 3 / 42 m); EXP-014 compares F with a CEM policy re-tuned at each rung and with vanilla MAPPO trained there.

## Decision
- **Test split (EXP-015, 2026-12-07):** H2 and H3 confirmed at all three rungs; H4 gain confirmed at 6/60 m only. The 5/54 m gain does not hold on test (−0.56 [−1.11, +0.04]) and is withdrawn; the test result is the result (experiments/EXP-015-test-confirmation.md).
- **Transfer (H2, H3): supported at all rungs**, reported with the Gate S result (non-inferiority at 3/42 m not shown). **Fine-tuning (H4): partly supported** (54 and 60 m). No claim about pre-training's contribution (no scratch control).
- The size-free source is kept for the scalable-team line as the transfer source, labelled with its Gate S result; G1-T / g1t_noid remain the 3-drone parents. Follow-up (not pre-registered): a pooled-critic-only run at 3/42 m would separate the two changes behind the Gate S cost.
- Next: EXP-014 (F against re-tuned CEM and vanilla MAPPO at the rungs, D-030), after Gate B.

## QA
PASS WITH NOTES, attempt 1 (docs/qa/QA-EXP012-2026-12-06.md). Applied: notes 1–2 (Gate S wording, untested distance trend, early explained variance), 3 (interrupted 60 m attempt), 4 (cost about $9; COMPUTE rows), 5 (STATUS row), 6 (low clip fraction as a limitation), 7–10 (analysis commit, inline descriptive script, detection ranges, radio pattern, Sweep reference).
