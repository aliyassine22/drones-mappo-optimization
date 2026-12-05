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
- Missions are nested across team sizes (sim.team): target, drift, report and drift estimate are identical, and drone i has the same detector draws and radio links (among drones 0–2) in every size, so every comparison is paired by mission. Start positions are re-spaced along y = 8 m for each team size.

## Decision rules (pre-registered)
**Gate 1 (non-inferiority at 3 drones).** Metric: capped time to first detection (s). Δ₁ = g1t_noid − g1t, two-level bootstrap (missions within seeds; 10,000 resamples, seed 0), seeds 0–3, via `eval.compare --methods g1t g1t_noid --baseline g1t --parent-commit a44b784 b3bd823`.
- **Non-inferior** iff the upper end of the 95% interval of Δ₁ is below **+0.5 s** (about G1-T's own gain over G1).
- Otherwise: "removing the drone ID costs performance"; the transfer results are still reported, labelled with that cost, and EXP-012 must address it before any scaling claim.
- Also reported: the usual claim rule in the other direction (gain: interval below 0 and 4/4 seeds), detection, PPO diagnostics (KL, clip fraction, entropy, explained variance against the Gate 4 bands), and **g1t_noid − g1** (G1, EXP-002 runs, parent 515a5b0) with the same two-level bootstrap: `python -m eval.compare --root runs/exp011/compare_g1 --methods g1 g1t_noid --seeds 0 1 2 3 --baseline g1 --actions sampled --scripted runs/exp001/scripted --parent-commit 515a5b0 b3bd823 --out results/exp011/vs_g1_sampled` (run directories copied/linked under one root).
- Note on the margin (Gate S0 QA): +0.5 s is about G1-T's whole gain over G1 (−0.48 s), so "non-inferior to G1-T" alone cannot show that the ID-free actor keeps G1-T's advantage over G1; the g1t_noid − g1 contrast is reported for that. A tighter margin would be underpowered with 4 seeds.

**Transfer (H2, per team size n ∈ {2, 4, 5, 6}).** Reference R(n) = the best of B1 Sweep, B2 Greedy and B2r Radio-aware Greedy at size n (lowest mean capped time over the full split). Δₙ = g1t_noid(n) − R(n) in capped time, mission-level paired bootstrap of the seed-mean (10,000 resamples, seed 0), computed by `python -m experiments.exp011_transfer --root runs/exp011 --sizes 2 4 5 6`.
- **Transfers at n** iff the 95% interval of Δₙ lies below 0 **and** each of the 4 seeds has a lower mean capped time than R(n).
- Supported overall iff it transfers at all four sizes; partially if at some (reported per size).

**Descriptive (not part of the rules):** capped time and detection of g1t_noid against team size 2–6 (does adding drones help a policy trained with 3?), the gap to Sweep and Greedy at each size, per-radio results, duplicate-scan rate (more drones, more overlap), mode-action results.

## What would count against the setup
- Any change to the 3-drone code paths: Gate S0 checked same-machine base-vs-branch equivalence (experiments/s0_equivalence.py, 46/46 at 0691017 vs e89ba02) and the full suite; the 6 golden-fingerprint tests are machine-specific and ignored on this laptop (D-025).
- Leakage at other team sizes: S0 tests cover the radio-off local belief with 5 drones and, with real deliveries (scattered, burst25, reliable), each drone's belief against an oracle built from its own scans plus the records delivered to it; QA additionally checked n = 2, 5, 6 on the standard and private variants.
- A transfer evaluation that loaded a checkpoint other than the run's `final.pt` (hashes against `done.json`).

## Budget
4 training runs (about $1.5–2, from EXP-008/009) + 16 transfer evaluations × 2 action rules (about $1.5–2) + scripted references on CPU (under $0.5): **about $3–4** of the $30 (D-024).

## Pilot
Seed 900 (pilot-only), 10 updates, local GPU, no evaluation: checks that the run starts, PPO diagnostics are in range and nothing is NaN. Not a result.

## Pilot (not a result)
- 2026-12-05, commit e3b7f94, local RTX 3050 Ti, seed 900, 10 updates, `python -m algos.train --config configs/g1t_noid.yaml --seed 900 --out runs/exp011_pilot/g1t_noid/seed900 --device cuda --stop-after-updates 10`.
- Healthy: training detection 0.22 → 0.61, capped time 44.1 → 30.3 s; KL 0.004–0.007; clip fraction 0.019 → 0.082 (in the 0.05–0.3 band from update 4); entropy 2.19 → 1.95; explained variance 0.73 → 0.94; no NaN; 3 + 7.7 s per update.

## Deviations (all before any EXP-011 run)
- 2026-12-05, after Gate S0 QA attempt 1 (docs/qa/QA-S0-scalable-teams-2026-12-05.md): H2's reference changed from B2r alone to the best of B1/B2/B2r per size (B2r is not always the strongest: on 200 missions B2 beat it at 6 drones and Sweep tied it at 5); g1t_noid − g1 added to Gate 1's reported contrasts with a note on the margin; nesting wording corrected (starts are re-spaced per team size).
- 2026-12-05, before any EXP-011 result: **parents re-trained at the EXP-011 commit.** The EXP-008 (G1-T) and EXP-002 (G1) run files are not on this Modal account (the volume `drone-marl-runs` was created by the EXP-011 launch) and not in the repository (only their summaries and hashes). User: "use modal and get the runs". So G1-T (`g1t`) and G1 (`g1`), seeds 0–3, and the 3-drone scripted references are run again on Modal T4, pinned to the same commit as the g1t_noid runs (61791fc, `DRONE_COMMIT`), into `exp011/`. Gate 1 and the g1t_noid − g1 contrast use these same-commit parents (no `--parent-commit` needed); the EXP-008/EXP-002 numbers (12.56 s, 13.05 s) are reported alongside as context. With the flags off, this code reproduces the earlier configurations (Gate S0 equivalence); GPU training is not bit-deterministic, so the re-trained parents will differ slightly from the originals. Extra cost about $4 (EXP-011 total about $8 of the $30).

## Results
(not yet run)

## Interpretation
(not yet run)

## Decision
(not yet run)

## QA
(not yet run)
