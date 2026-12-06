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

## Arms (seeds 0–3)
| arm | what |
|---|---|
| S | source: size-free G1-T, 3 drones, 42 m, 2e6 survival-weighted joint steps |
| Z | S zero-shot at each rung |
| F | S fine-tuned at each rung, actor and critic, **3e5 survival-weighted joint steps (15% of a full run)**; critic-only warm-up for the first **5 updates** (actor frozen) |
| C | short from-scratch control at each rung, same budget as F (3e5), no warm-up |
| X | full from-scratch run (2e6), **largest rung only (6 drones, 60 m)**, additional observation |

## Evaluation
Validation split, 1000 missions × 5 radios, sampled actions primary, mode secondary, at every rung. Scripted references (Sweep, Greedy, Radio-aware Greedy) re-run at each rung on the same missions. Checkpoint hashes checked against `done.json`.

## Decision rules (pre-registered)
- **Gate S (source, 3 drones, 42 m):** S − EXP-011 g1t_noid, two-level bootstrap, non-inferior iff upper 95% < +0.5 s. If it fails, the transfer arms still run, labelled with that cost.
- **Transfer (primary), per rung n ∈ {4, 5, 6}, for Z and for F:** reference = best of the three scripted policies at that rung; transfers iff the 95% interval of (learned − reference) lies below 0 and 4/4 seeds are better.
- **Fine-tune value:** F − Z and F − C per rung, two-level bootstrap; gain iff interval below 0 and 4/4 seeds. F beating C attributes the gain to pre-training.
- **Descriptive:** X vs Z and F at 6 drones; duplicate rate against Sweep at each rung; capped time and detection along the ladder.

## Budget (estimate)
Source ≈ $3; zero-shot evaluations ≈ $1; F + C, 3 rungs × 4 seeds ≈ $3–4; X at 6 drones, 4 seeds ≈ $6–8. About $13–16 of the ≈ $21 left (D-024). The per-run cost at each rung is measured in the pilots, before Gate S2 closes; if the measured total exceeds the remaining budget, the implementer stops and asks the user before any run (no silent reduction of seeds).

## Order of work
1. Code: size-free network, map-size parameter, scaling rules, fine-tune entry point, tests.
2. Infrastructure gate (QA), including the same-machine check that 3-drone, 42 m results with the new flags off are unchanged (D-025).
3. Pilots, then S; Gate S; then Z, F, C, X; analysis; EXP-012 QA.

## Pilots (not a result)
- 2026-12-06, commit c7ae224, Modal T4, seed 900 (pilot-only), 10 updates, no evaluation: source `g1t_sf` at 3 drones / 42 m (`--runs g1t_sf:900 --stop-after 10 --no-eval`) and `g1t_sf_scratch` at 4/48, 5/54, 6/60 (`--rung-runs g1t_sf_scratch --rungs 4@48,5@54,6@60 --seeds 900 --stop-after 10`). (A first launch at 229c2af failed at import before training: `experiments` not on the container path; fixed in c7ae224.)
- Healthy at every rung: training detection rose to 0.72 (42 m), 0.84 (48), 0.84 (54), 0.83 (60) within 10 updates; KL 0.003–0.009; explained variance 0.89–0.96; no NaN; crash ≤ 0.08. Clip fraction 0.05–0.09 at 42 m, 0.02–0.06 at the larger rungs (below the 0.05 band early in training; watched in the runs).
- **Time per update (T4):** 9.7 s (42 m), about 20 s (48), 35 s (54), 49 s (60). Survival-weighted steps per early update: about 18k (42 m) to 25k (60 m).
- **Cost estimate from the pilots** (T4 $0.84/h): S, 4 seeds, about $3 with evaluation; Z (zero-shot evaluations at 3 rungs × 4 seeds × 2 action rules) about $1.5; F and C (3e5 steps, about 15–25 updates per rung, plus evaluation) about $7.5 together; scripted references under $0.5; **X (2e6 steps at 6 drones / 60 m, about 150–200 updates × 49 s) about $2 per seed, $8 for 4 seeds**. Total **about $20**, against about $21 left (D-024): no margin. Per the budget rule above, the implementer asks the user before the runs (X is the only arm whose seed count could change; it is an additional observation, not a decision rule). Pilot spend $0.28.

## Results / Interpretation / Decision / QA
(not yet run)
