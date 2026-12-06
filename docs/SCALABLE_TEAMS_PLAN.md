# Scalable teams: plan (branch `feat/scalable-teams`)

Status: **S0 in progress** (2026-12-05). Decisions D-021 to D-024. Literature: [docs/notes/literature-scalable-marl-2026-12-05.md](notes/literature-scalable-marl-2026-12-05.md).

## Goal
Make the trained search policy work with a different number of drones than it was trained with (and, in a later stage, a larger map), and measure what that gives. Research question: **does an expected-detection MAPPO policy (G1-T) trained with 3 drones transfer to 2, 4, 5 and 6 drones, and does training on mixed team sizes do better?**

## Rules (same as the rest of the project)
- One research change per flag, default off. With every new option off, the code reproduces its parents bit for bit: the golden fingerprints in `tests/data/` (B4 b3bd823, G1 4c17303, G1-T a44b784, hard 158a0e3, standard/hard fff77cd, private) and the old-repository equivalence test must pass unchanged.
- `ENV_VERSION` stays 1.0: the default 3-drone world is unchanged; other team sizes are a new, recorded setting (`drones` in every config, evaluation header and ledger line).
- Every experiment is pre-registered in `experiments/` before launch, piloted, run on seeds 0–3 (D-010), evaluated on the validation split only, compared with `eval.compare`, and gated by the qa-reviewer (max 3 attempts). Null results are recorded. **No test split is used** in this extension without asking the user.
- Merge into `main` only after QA PASS and the user's agreement.

## Design
### Environment and beliefs: team size is a parameter (`drones`, default 3)
| Part | Rule | Why |
|---|---|---|
| `sim/team.py` (new) | `starts(n)`: evenly spaced along y = 8 m, centred on x = 21, spacing min(9, 36/(n−1)) m (n = 3 gives the old (12, 8), (21, 8), (30, 8)); `links(n)`: directed pairs in the old order | One place for team-size rules |
| Detectors (`scenario.py`) | The old (100, 3) draw from the mission stream is kept as is; drones 4+ draw from a separate stream `SeedSequence([seed, 703])` (drone-major); n < 3 uses the first n columns | 3-drone missions unchanged; teams are **nested** (drone i has the same detector draws in every team size; starts are re-spaced per size), so comparisons across team sizes are paired |
| Radio traces (`radio.py`) | Links among drones 0–2 come from the old 3-drone trace; every other link (a, b) from `SeedSequence([seed, 701, a, b])` with the same per-link rule | Same reasons; each link still loses exactly 25 of 100 slots |
| Private reports | Drones 0–2 from the old stream; drones 4+ from `SeedSequence([seed, 702, 1])` | Same reasons |
| Beliefs (`belief/particles.py`) | N + 1 viewers; per-viewer random streams already keyed by viewer | Unchanged for n = 3 |
| Scripted references | Sweep: sectors of width 42/n (identical for n = 3); Greedy and Radio-aware Greedy: sector width 42/n (already); **CEM-tuned (B3) refuse n ≠ 3** (inference-only ports tuned for 3 drones) | No silent misuse of a 3-drone policy |

Map size stays 42 m in S0/S1 (EXP-011). It becomes a parameter in EXP-012 (D-027), with its own infrastructure gate.

### Networks: two flags, one change each
| Flag | Change | Used first in |
|---|---|---|
| `actor.no_drone_id` | The shared actor drops its 3-wide drone-ID one-hot; otherwise the same network. It then runs for any number of drones. | EXP-011 |
| `critic.pooled` | Critic input of fixed width for any team size: global belief, mean and max of the local beliefs, drone-count map, time (5 channels instead of 8). Value per mission, invariant to drone order. | EXP-012 |

Without `actor.no_drone_id` (and `critic.pooled` for the critic) a run with `drones != 3` is refused. The G1/G1-T reward code is unchanged: q_t is already a product over the scanning drones.

### Evaluation
- `eval.rl_eval --drones N` evaluates a checkpoint with N drones (refused for actors that need the drone ID when N ≠ 3); `eval.scripted_eval --drones N`.
- Headers and ledger lines record `drones`; `eval.compare` refuses mixing team sizes (a missing field means 3, as in every earlier record).
- Modal: `eval_transfer` (copy of a finished run evaluated at another team size) and `scripted --drones N`.

## Stages
| Stage | Content | Gate | Budget |
|---|---|---|---|
| **S0** | Infrastructure above + tests | Gate S0 (QA) | none (CPU) |
| **S1a, EXP-011** | Train G1-T with `actor.no_drone_id` at 3 drones; Gate 1: non-inferior to G1-T; then zero-shot evaluation at 2, 4, 5, 6 drones against Sweep and the Greedy references at the same team size | EXP-011 QA | about $3–4 |
| EXP-012 (D-027) | Size-free 3-drone G1-T source at 42 m; transfer to 4/48 m, 5/54 m, 6/60 m: zero-shot and short fine-tune vs scripted references; same-budget scratch control; full scratch at 6 drones only (experiments/EXP-012-scaled-transfer.md) | infrastructure gate + QA | about $13–16 |
| EXP-013 (deprioritised, D-026) | G2 Per-Drone Credit at 6 drones (credit dilution) | QA | only if budget and time remain after EXP-012 |

## EXP-012 infrastructure: map size (Gate S2, D-027)
Fixed before any EXP-012 code, pilot or run. The default map (42 m) reproduces the current code bit for bit; everything below applies only when `size` differs.

### Map size as a parameter (`sim/arena.py`)
Allowed sides: multiples of the 3 m cell from 30 to 72 m. Scale s = side / 42. Physical quantities are **not** scaled: cell 3 m, speed, altitude, footprint radius, detection probability, report noise sigma (6.8 m), drift limit (0.095 m/step) and drift-estimate noise, radio ring buffer, message sizes.

| quantity | rule | 42 m | 48 m | 54 m | 60 m |
|---|---|---|---|---|---|
| grid | side / 3 | 14 | 16 | 18 | 20 |
| time limit (steps) | round(100 s) | 100 | 114 | 129 | 143 |
| public report box | [11, 14]·s to [31, 30]·s (same relative placement) | as now | scaled | scaled | scaled |
| clips | target start [2, L−2], target path [1, L−1], forecast [0, L], particles as the target | as now | | | |
| starts | y = 8 m; centred on L/2; spacing min(9, (L − 6)/(n − 1)) m | as now | | | |
| radio loss per link | scattered: round(0.25 H) slots; bursts of 5 or 25 slots, round(0.25 H / length) bursts (at least 1), gap 11 | 25 | 28/30/25 | 32/30/25 | 36/35/25 |
| particles | round(2048 s²) per viewer | 2048 | 2675 | 3385 | 4180 |
| belief input | log1p(cells · p), cells of the map | 196 | 256 | 324 | 400 |
| time channel | t / H | | | | |
| scripted references | sectors of width L / n; Sweep lanes scaled with the sector; Sweep rows every 5 m from y = 8 m to at most L − 4 m (added at Gate S2 QA attempt 1: 7 rows at 42 m as now, 8/9/10 rows at 48/54/60 m) | as now | | | |

Radio loss fractions at 48/54/60 m (scattered / burst5 / burst25): 24.6/26.3/21.9%, 24.8/23.3/19.4%, 25.2/24.5/17.5% (25% at 42 m). Burst25 cannot keep 25% with whole bursts; reported, not corrected.

Mission ids are the same split ids at every size; each mission's random draws follow the same call order (report, target, drift, estimate, detectors), with the report uniforms mapped into the scaled box. Missions are therefore not paired across sizes (the time limit changes the detector draw), only within a size, which is all EXP-012 compares.

Physics `bullet`, the PettingZoo wrapper and the CEM-tuned B3 policies refuse sizes other than 42.

### Size-free networks (flag `net.size_free`, needs `actor.no_drone_id` and `critic.pooled`)
The convolution trunk is unchanged (three 3 × 3 layers, 32 channels, padding 1); the flatten + linear layer that fixes the grid size is replaced by pooling:
- **Actor:** [features at the drone's own cell (inner product with its position channel), mean over the map, max over the map] → 128 → 9 actions.
- **Critic** (pooled inputs, `critic_obs_pooled`): [mean over the map, max over the map] → 128 → 1.
Any grid size, any team size, permutation-equivariant (actor) and invariant (critic) over drones.

### Fine-tuning
`init_from` (path of a finished run's `final.pt`): actor, critic and value normaliser start from it (optimizer fresh); `actor_freeze_updates` (critic-only warm-up). EXP-012: fine-tune and same-budget scratch control **3e5 survival-weighted joint steps (15% of a full run)**; warm-up **5 updates** with the actor frozen (fine-tune only); learning rate as for a full run, decaying linearly over the 3e5 steps.

### Evaluation and records
`size` in configs, evaluation headers (`eval.rl_eval --size`, `eval.scripted_eval --size`), ledger and `eval.compare` (missing = 42; mixing sizes refused). Modal: transfer evaluations at (drones, size) pairs and fine-tune runs from a run on the volume.

### Parent fingerprint for Gate S
`tests/data/g1t_noid_cpu_fingerprint_61791fc.json` (g1t_noid CPU training fingerprint) was recorded on the implementer's laptop at the EXP-011 run commit 61791fc and is registered in `compare.GOLDEN_PARENTS`, so Gate S can compare the EXP-012 source with the EXP-011 runs (`--parent-commit 61791fc…`). Machine-specific (D-025) in the opposite direction to the six older goldens: it passes on this laptop and will likely fail on the other collaborator's.

### Gate S2 checks
(Reworded at Gate S2 QA attempt 1.) Default map bit-identical (same-machine base-vs-head equivalence, D-025, plus the suite); arena rules above unit-tested; information rules (radio off, lossy oracle) at 60 m with 6 drones; the private variant and the hard/mismatch variants are refused at other map sizes (Config and VecSearch; they are not defined there); size-free networks equivariant/invariant and running at every grid size; fine-tune loading and the warm-up freezing tested; compare/ledger refuse mixed sizes.

## Log
- 2026-12-05: plan agreed with the user (defaults: G1-T base, S0 + S1a now, team sizes {2, 3, 4, 5, 6}); branch created from `e89ba02`; nothing pushed from the test-split work yet.
- 2026-12-05: S0 code written (sim/team.py, scenario/radio/env/beliefs take `drones`, algos/scalable.py, flags, rl_eval/scripted_eval `--drones`, compare team-size checks, Modal `--transfer`); tests/test_scalable_teams.py; EXP-011 pre-registered with experiments/exp011_transfer.py.
- 2026-12-05: **the stored golden fingerprints do not reproduce on this machine even at the untouched base commit e89ba02** (training losses differ in the 4th–7th significant digit after the first update; rollouts identical; deterministic run to run). So Gate S0 proves the 3-drone paths unchanged by a same-machine base-vs-branch comparison (experiments/s0_equivalence.py), in addition to the test suite.
- 2026-12-05: Gate S0 attempt 1 FAIL, fixed (81ed432). D-025: the 6 golden tests are machine-specific (recorded on the other collaborator's laptop) and ignored here; same-machine equivalence replaces them as the gate.
- 2026-12-06: D-026: EXP-013 is not a priority (user). Order after EXP-011: owed S0 tests, EXP-012, then S2 (map size).
- 2026-12-06: EXP-011 results recorded (awaiting QA): Gate 1 non-inferior; transfers at 2, 4, 5, 6 drones; duplicate rate rises away from the trained size (input for EXP-012). About $8.6 spent of $30.
- 2026-12-06: EXP-011 QA PASS WITH NOTES (attempt 1). Owed tests added (Gate S0 notes 4–5, EXP-011 note 7); mutants M03–M05, M07 caught.
- 2026-12-06: D-027: EXP-012 replaced by scaled transfer (team and map grow together); mixed-size draft and S2 absorbed.
- 2026-12-06: Gate S2 QA attempt 1 FAIL (tests missed 14 of 29 mutants; compare label checks too loose; pre-registration ambiguous). Fixed: tests for each surviving mutant (all caught), compare `check_exp012_run`, experiments/exp012_transfer.py, rewritten EXP-012 rules (H1–H4). User: X dropped (D-028), scratch control C dropped (D-029).
- 2026-12-06: Gate S2 QA attempt 2 FAIL (fine-tune not tied to its source seed; H4 command missing --policies; compare check untested where called). Fixed with tests (each re-inserted mutant caught).
