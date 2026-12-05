# EXP-011: ID-free actor and zero-shot transfer to other team sizes (scalable teams, S1a)

- Date / author: 2026-12-05, implementation agent. Written **before** any EXP-011 training or evaluation (only S0 smoke tests have run; none is a result).
- Branch / commit: `feat/scalable-teams`; the code commit is recorded in every manifest and evaluation header. Runs start only after Gate S0 passes.
- Increment: scalable teams, stage S1a (docs/SCALABLE_TEAMS_PLAN.md, D-021 to D-024).
- Parent: **G1-T** (EXP-008 runs, commit a44b784, golden parent; D-018). Scripted references at 3 drones: EXP-001 (b3bd823).

## Question
1. **Gate 1:** does removing the drone-ID input from G1-T's shared actor cost performance with the original 3 drones?
2. **Transfer:** does the ID-free G1-T actor, trained with 3 drones only, work zero-shot with 2, 4, 5 and 6 drones, compared with the scripted references evaluated at the same team size?

## Change (one research change, flag `actor.no_drone_id`, default off)
- Config `configs/g1t_noid.yaml` = `configs/g1t_time_aligned.yaml` + `actor.no_drone_id: true`. The actor is `algos.scalable.IdFreeActor`: the same network as `Actor` without the 3-wide drone-ID one-hot. Critic, reward, discount, survival weighting and budget are G1-T's (the critic stays the 3-drone `CentralCritic`: training is at 3 drones; `critic.pooled` is EXP-012).
- Everything else: setting E (base.yaml), standard task, uniform training radios, 2e6 survival-weighted joint steps, seeds 0–3 (D-010), 3 drones.

## Evaluation (fixed before any result)
- Validation split, all 1000 missions × 5 radio conditions (crossed design), fast physics, `final.pt`, **sampled actions primary**, mode secondary (D-004), batch 100, CUDA T4.
- Team sizes: 3 (Gate 1, normal run evaluation) and 2, 4, 5, 6 (transfer: `modal run cloud/modal_runs.py --exp exp011 --transfer g1t_noid:2,4,5,6`; copies of the run directories under `exp011/n<k>/`).
- Scripted references at each transfer size: B1 Sweep, B2 Greedy, B2r Radio-aware Greedy (sectors of width 42/n). CEM-tuned B3 exists only for 3 drones (refused otherwise) and is reported at 3 drones only.
- Missions are nested across team sizes (sim.team): drone i has the same start rule, detector draws and radio links in every size, so every comparison is paired by mission.

## Decision rules (pre-registered)
**Gate 1 (non-inferiority at 3 drones).** Metric: capped time to first detection (s). Δ₁ = g1t_noid − g1t, two-level bootstrap (missions within seeds; 10,000 resamples, seed 0), seeds 0–3, via `eval.compare --methods g1t g1t_noid --baseline g1t --parent-commit a44b784 b3bd823`.
- **Non-inferior** iff the upper end of the 95% interval of Δ₁ is below **+0.5 s** (about G1-T's own gain over G1).
- Otherwise: "removing the drone ID costs performance"; the transfer results are still reported, labelled with that cost, and EXP-012 must address it before any scaling claim.
- Also reported: the usual claim rule in the other direction (gain: interval below 0 and 4/4 seeds), detection, PPO diagnostics (KL, clip fraction, entropy, explained variance against the Gate 4 bands).

**Transfer (H2, per team size n ∈ {2, 4, 5, 6}).** Δₙ = g1t_noid(n) − B2r(n) in capped time, mission-level paired bootstrap of the seed-mean (`eval.compare` scripted-vs-baseline, 10,000 resamples, seed 0).
- **Transfers at n** iff the 95% interval of Δₙ lies below 0 **and** each of the 4 seeds has a lower mean capped time than B2r(n).
- Supported overall iff it transfers at all four sizes; partially if at some (reported per size).

**Descriptive (not part of the rules):** capped time and detection of g1t_noid against team size 2–6 (does adding drones help a policy trained with 3?), the gap to Sweep and Greedy at each size, per-radio results, duplicate-scan rate (more drones, more overlap), mode-action results.

## What would count against the setup
- Any change to the 3-drone code paths: Gate S0 checks golden-parent equivalence on one machine (experiments/s0_equivalence.py) and the full test suite.
- Leakage at other team sizes (S0 tests: radio-off local belief uses only own scans with 5 drones).
- A transfer evaluation that loaded a checkpoint other than the run's `final.pt` (hashes against `done.json`).

## Budget
4 training runs (about $1.5–2, from EXP-008/009) + 16 transfer evaluations × 2 action rules (about $1.5–2) + scripted references on CPU (under $0.5): **about $3–4** of the $30 (D-024).

## Pilot
Seed 900 (pilot-only), 10 updates, local GPU, no evaluation: checks that the run starts, PPO diagnostics are in range and nothing is NaN. Not a result.

## Results
(not yet run)

## Interpretation
(not yet run)

## Decision
(not yet run)

## QA
(not yet run)
