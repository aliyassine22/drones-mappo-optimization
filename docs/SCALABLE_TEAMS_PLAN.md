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

## Log
- 2026-12-05: plan agreed with the user (defaults: G1-T base, S0 + S1a now, team sizes {2, 3, 4, 5, 6}); branch created from `e89ba02`; nothing pushed from the test-split work yet.
- 2026-12-05: S0 code written (sim/team.py, scenario/radio/env/beliefs take `drones`, algos/scalable.py, flags, rl_eval/scripted_eval `--drones`, compare team-size checks, Modal `--transfer`); tests/test_scalable_teams.py; EXP-011 pre-registered with experiments/exp011_transfer.py.
- 2026-12-05: **the stored golden fingerprints do not reproduce on this machine even at the untouched base commit e89ba02** (training losses differ in the 4th–7th significant digit after the first update; rollouts identical; deterministic run to run). So Gate S0 proves the 3-drone paths unchanged by a same-machine base-vs-branch comparison (experiments/s0_equivalence.py), in addition to the test suite.
- 2026-12-05: Gate S0 attempt 1 FAIL, fixed (81ed432). D-025: the 6 golden tests are machine-specific (recorded on the other collaborator's laptop) and ignored here; same-machine equivalence replaces them as the gate.
- 2026-12-06: D-026: EXP-013 is not a priority (user). Order after EXP-011: owed S0 tests, EXP-012, then S2 (map size).
- 2026-12-06: EXP-011 results recorded (awaiting QA): Gate 1 non-inferior; transfers at 2, 4, 5, 6 drones; duplicate rate rises away from the trained size (input for EXP-012). About $8.6 spent of $30.
- 2026-12-06: EXP-011 QA PASS WITH NOTES (attempt 1). Owed tests added (Gate S0 notes 4–5, EXP-011 note 7); mutants M03–M05, M07 caught.
- 2026-12-06: D-027: EXP-012 replaced by scaled transfer (team and map grow together); mixed-size draft and S2 absorbed.
