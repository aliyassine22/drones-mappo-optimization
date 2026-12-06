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

## Pilot (not a result)
Plan: seed 900 (pilot-only), 10 updates, local GPU, no evaluation: checks that the run starts, PPO diagnostics are in range and nothing is NaN.
- 2026-12-05, commit e3b7f94, local RTX 3050 Ti, seed 900, 10 updates, `python -m algos.train --config configs/g1t_noid.yaml --seed 900 --out runs/exp011_pilot/g1t_noid/seed900 --device cuda --stop-after-updates 10`.
- Healthy: training detection 0.22 → 0.61, capped time 44.1 → 30.3 s; KL 0.004–0.007; clip fraction 0.019 → 0.082 (in the 0.05–0.3 band from update 4); entropy 2.19 → 1.95; explained variance 0.73 → 0.94; no NaN; 3 + 7.7 s per update.

## Deviations (all before any EXP-011 result)
- 2026-12-05, after Gate S0 QA attempt 1 (docs/qa/QA-S0-scalable-teams-2026-12-05.md): H2's reference changed from B2r alone to the best of B1/B2/B2r per size (B2r is not always the strongest: on 200 missions B2 beat it at 6 drones and Sweep tied it at 5); g1t_noid − g1 added to Gate 1's reported contrasts with a note on the margin; nesting wording corrected (starts are re-spaced per team size).
- 2026-12-05, before any EXP-011 result (g1t_noid training had started 11 minutes earlier; no evaluation existed): **parents re-trained at the EXP-011 commit.** The EXP-008 (G1-T) and EXP-002 (G1) run files are not on this Modal account (the volume `drone-marl-runs` was created by the EXP-011 launch) and not in the repository (only their summaries and hashes). User: "use modal and get the runs". So G1-T (`g1t`) and G1 (`g1`), seeds 0–3, and the 3-drone scripted references are run again on Modal T4, pinned to the same commit as the g1t_noid runs (61791fc, `DRONE_COMMIT`), into `exp011/`. Gate 1 and the g1t_noid − g1 contrast use these same-commit parents (no `--parent-commit` needed); the EXP-008/EXP-002 numbers (12.56 s, 13.05 s) are reported alongside as context. With the flags off, this code reproduces the earlier configurations (Gate S0 equivalence); GPU training is not bit-deterministic, so the re-trained parents will differ slightly from the originals. Extra cost about $4 (EXP-011 total about $8 of the $30).

## Results
All runs and evaluations at commit 61791fc (manifests `git_dirty: false`), Modal T4 (training, RL evaluation) and CPU (scripted). Validation split, 1000 missions × 5 radios, full split. Every evaluated checkpoint's sha256 equals its run's `done.json` (checked for all 24 three-drone and 32 transfer evaluations). Raw-file hashes: results/exp011/raw_files_sha256.txt.

**Runs.** g1t_noid, g1t, g1: seeds 0–3, 246–255 updates each, all completed (`done.json`). PPO diagnostics (results/exp011/vs_g1t_sampled/table.md): mean KL 0.0042–0.0047; mean clip fraction 0.048–0.055; explained variance 0.97–0.99 at the end; entropy 2.19 → 0.50–0.53. The only Gate 4 flag is a mean clip fraction just under 0.05 (0.048–0.049) in g1t seeds 2, 3 and g1t_noid seed 0, the same pattern in parent and child; not a failure of the run.

**3-drone scripted references (re-run at 61791fc)** reproduce EXP-001 exactly: Sweep 27.593, Greedy 21.720, Lookahead (B3) 14.011 s (EXP-001 ledger values 27.5935, 21.72, 14.0107).

**Gate 1 (non-inferiority at 3 drones), primary = sampled actions** (`python -m eval.compare --root runs/exp011 --methods g1t g1t_noid --seeds 0 1 2 3 --baseline g1t --actions sampled --scripted runs/exp011/scripted --out results/exp011/vs_g1t_sampled`):

| actions | g1t (s) | g1t_noid (s) | Δ₁ = g1t_noid − g1t [95%] | upper < +0.5 s? | detection Δ |
|---|---|---|---|---|---|
| sampled (primary) | 12.600 ± 0.132 | 12.687 ± 0.128 | **+0.087 [−0.269, +0.441]**, 1/4 seeds lower | **yes** | +0.001 [−0.006, +0.007] |
| mode | 12.625 ± 0.144 | 12.627 ± 0.250 | +0.002 [−0.406, +0.416], 2/4 | yes | 0.000 [−0.007, +0.007] |

Gain claim (interval below 0 and 4/4): no, in both action rules.

**g1t_noid − g1** (same-commit G1 parents; `--methods g1 g1t_noid --baseline g1`, results/exp011/vs_g1_*): sampled −0.299 [−0.725, +0.132], 4/4 seeds lower; mode −0.446 [−0.942, +0.042], 4/4. ("Seeds lower" is eval.compare's definition throughout: each g1t_noid seed's mean against the parent's mean over seeds. Paired by seed index, sampled would be 3/4.) Neither interval is below 0, so no gain over G1 is claimed.

**Context (exploratory, not pre-registered):** the re-trained parents at 61791fc give g1t 12.60 s and g1 12.99 s (EXP-008/EXP-002 originals: 12.56 and 13.05 s); g1t − g1 = −0.386 [−0.822, +0.054], 4/4 (results/exp011/context_g1t_vs_g1_sampled). So the same-commit re-run of G1-T vs G1 also falls just short of the claim rule that EXP-008 met (−0.48 [−0.89, −0.07]): the G1-T advantage is about 0.4 s and near the resolution of 4 seeds.

**Transfer (H2), sampled primary** (`python -m experiments.exp011_transfer --root runs/exp011 --sizes 2 4 5 6 --actions sampled --out results/exp011/transfer_sampled.md`):

| drones | g1t_noid capped s (seed SD) | detection | Sweep | Greedy | Radio-aware Greedy | best reference | Δₙ [95%] | seeds better | transfers |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 18.29 (0.41) | 0.891 | 34.74 | 26.05 | 25.74 | B2r | −7.45 [−8.50, −6.39] | 4/4 | **yes** |
| 4 | 12.15 (0.22) | 0.966 | 22.60 | 19.33 | 19.14 | B2r | −6.99 [−7.85, −6.17] | 4/4 | **yes** |
| 5 | 11.27 (0.29) | 0.977 | 19.07 | 17.05 | 16.98 | B2r | −5.71 [−6.57, −4.87] | 4/4 | **yes** |
| 6 | 10.09 (0.25) | 0.983 | 16.52 | 15.58 | 15.93 | B2 | −5.49 [−6.42, −4.55] | 4/4 | **yes** |

Mode actions (results/exp011/transfer_mode.md): −7.20 [−8.29, −6.14], −7.06 [−7.91, −6.23], −5.71 [−6.58, −4.86], −5.42 [−6.35, −4.48]; transfers at all four sizes.

**Descriptive** (`python -m experiments.exp011_descriptive --root runs/exp011`, results/exp011/descriptive_by_team_size.md, sampled):

| drones | capped s | detection | duplicate rate | Sweep dup. | Greedy dup. | Radio-aware Greedy dup. | radio off − reliable (s, seed means, no interval) |
|---|---|---|---|---|---|---|---|
| 2 | 18.29 | 0.891 | 0.067 | 0.000 | 0.082 | 0.150 | +1.04 |
| 3 (trained) | 12.69 | 0.954 | 0.028 | 0.000 | 0.053 | 0.237 | +0.42 |
| 4 | 12.15 | 0.966 | 0.134 | 0.091 | 0.093 | 0.343 | +0.93 |
| 5 | 11.27 | 0.977 | 0.098 | 0.143 | 0.083 | 0.325 | +0.82 |
| 6 | 10.09 | 0.983 | 0.179 | 0.189 | 0.106 | 0.401 | +0.95 |

Scripted duplicate rates (added after QA note 1) are context for density: on the fixed 42 m map, more drones overlap more even for Sweep, which has none at 2–3 drones.

**Cost** (runner estimates, container minutes × T4 rate, image builds excluded): g1t_noid training + 3-drone evaluation $2.49; g1t and g1 parents $5.09; transfer evaluations and scripted references at 2/4/5/6 drones (14.5 min wall, up to 4 T4) about $0.6–0.8; 3-drone scripted references (CPU) under $0.3. **Total about $8.6** of the $30 (D-024).

## Interpretation
- **Gate 1: removing the drone ID costs no measurable performance at 3 drones.** The upper end of the interval (+0.44 s sampled, +0.42 s mode) is below the pre-registered +0.5 s margin. As the margin note says, this margin is about G1-T's whole gain over G1, so non-inferiority alone does not show that the ID-free actor keeps G1-T's advantage. The g1t_noid − g1 contrast (−0.30 s sampled, 4/4, interval crossing 0) is in the right direction but not a claim; the same-commit g1t − g1 contrast (−0.39 s, also crossing 0) shows that 4 seeds cannot resolve differences of this size here. The safe reading: the ID-free actor performs like G1-T within about ±0.4 s.
- **Transfer: supported at all four sizes** by the pre-registered rule, in both action rules, by 5.5–7.5 s against the best untuned scripted reference at each size. Caveat: at other team sizes the references are B1/B2 heuristics only; the CEM-tuned B3 policies (14.0–14.9 s at 3 drones, about 1.3 s behind the learned policy there) exist only for 3 drones. So "transfers" means "clearly better than the available heuristics", not "as good as a policy tuned for that size".
- **Descriptive, not confirmatory (reworded after QA note 1).** Adding drones helps a policy trained with 3, monotonically (18.3 → 12.7 → 12.2 → 11.3 → 10.1 s; detection 0.89 → 0.98). Going from 3 to 4 drones gains only 0.54 s. The duplicate rate is lowest at the trained size (0.028) and higher at 4–6 (0.10–0.18), but this is confounded by density: Sweep, which never overlaps at 2–3 drones, reaches 0.09–0.19 at 4–6, and the learned policy is near or below Sweep there; its rate is not monotone in distance from 3 (0.134 at 4, 0.098 at 5). The radio-off minus reliable difference is larger away from 3 (0.42 s at 3, 0.8–1.0 s elsewhere), but it is a difference of seed means without an interval. These patterns are consistent with weaker coordination at untrained sizes but do not establish it. EXP-012 (training on mixed team sizes) should pre-register its duplicate-rate outcome against a density reference (Sweep at the same size).
- Map size is fixed (42 m) at every team size; larger teams on the same map are denser. Map scaling is S2 (D-021, D-026).

## Decision
- **Keep `actor.no_drone_id`** for the scalable stages: non-inferior to G1-T at 3 drones (Gate 1 passed), and it transfers zero-shot to 2, 4, 5 and 6 drones (H2 supported at all sizes). G1-T remains the 3-drone parent for non-scalable work (D-018); no change to the best-method line.
- **Next:** the tests owed from Gate S0 (QA notes 4–5) before EXP-012; then EXP-012 (mixed team sizes with `critic.pooled`, compared with this EXP-011 actor at every size, with the duplicate rate as a pre-registered secondary outcome); then S2 (map size). EXP-013 deprioritised (D-026).

## QA
PASS WITH NOTES, attempt 1 (docs/qa/QA-EXP011-2026-12-06.md). Applied in the record: note 1 (duplicate-rate wording, scripted context), note 3 (seed-count definition), note 5 (heading, single pilot section); note 6 (ledgers and log.jsonl hashes) and note 8 (COMPUTE header) applied in the files named there; note 2 (G1-T vs G1 re-run does not meet the claim rule) recorded in STATUS and owed to EXP-008 and the paper at the next paper update; note 7 (test for exp011_descriptive) and note 9 (owed Gate S0 tests) before EXP-012.
