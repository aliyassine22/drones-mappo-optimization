# Audit of the old repository (Phase 1)

Source: `https://github.com/sleimanelhajj/RL-Project.git`, commit `3f6691029f26bb1ab1b6ce759522fcb9d9817021`, cloned read-only into `third_party/old-repo/` (git-ignored). All paths below are inside `drone-radio-flight/`. `file:line` refers to that commit. "Checked by running" means I executed the old code (Python 3.12.4, NumPy 1.26.3; scripts in the session scratchpad); everything else is read from source.

Environment caveat: the old repo pins NumPy 2.5.4 and Python 3.13.7 (`requirements.txt`, LITERATURE_EXPERIMENT.md). This machine has NumPy 1.26.3. The RNG and simulation calls behave as documented here, but **bit-identical agreement with the stored CSVs across NumPy versions is not yet established** (Phase 4 checks the PyBullet targets, Phase 2 compares new against old on the *same* interpreter).

## 1. What to port

### 1.1 Constants (`mission.py:5-19`)
`DRONES=3`, `HORIZON=100`, `SIZE=42`, `CELL=3`, `GRID=SIZE//CELL=14`, `ALTITUDE=4.0`, `RADIUS=3.4`, `SPEED=3.4`, `LOSS=25`, `COST=.001`. `DIRECTIONS` (`:16`) = 8 unit vectors at multiples of 45° starting at +x, then `[0,0]` for scan (index 8). `CENTERS` (`:18`) = cell centres, x fastest. `LINKS` (`:19`) = all ordered pairs `(a,b)`, a≠b, in order `(0,1),(0,2),(1,0),(1,2),(2,0),(2,1)`. Starts `(12,8),(21,8),(30,8)` at altitude 4 (`:51-52`).
Cell index (`:92-94`): `clip(int(xy/3), 0, 13)`, flattened as `x + 14*y`.

### 1.2 Physics
- `flight.py:4-14`: `MASS=.45`, `GRAVITY=9.81`, `ARM=.13`, `INERTIA=[.008,.008,.014]`, `YAW_COEFFICIENT=.025`, `DT=.025`, `TICKS=20`. `MIX` and `INVERSE_MIX` at `:10-12`.
- `update_motors` `:25-37`: velocity loop (gain 2.1, clip ±4), attitude PD (45/11), wanted tilt clip ±.39, altitude PD (3.6/2.9), tilt-compensated thrust with floor .55, motor clip `[0, 3.2]`, first-order motor lag `DT/.065`.
- `advance` `:39-57`: 20 Euler ticks per step, body rates, ZYX kinematics, drag `.16·v`, gravity. `rates`, `angles`, `vel`, `pos` updated in that order.
- `bullet_flight.py`: subclasses `Flight`, reuses `update_motors` (`:60`); cylinder bodies, ground plane, drag as external force, `localInertiaDiagonal=INERTIA`, damping 0. `contact` (`:15`, reset at `:57`, set `:78-81`) is per mission: true if any body of that mission was in contact at any tick of the step. `close()` `:83-86` must be called. Missions are separated by 120 m in x (`:16-17`), so numerics depend on the mission's index in its batch.

### 1.3 Scenario and RNG order (`mission.py:54-66`)
Per mission `rng = default_rng(int(seed))`, then exactly in this order: `uniform([11,14],[31,30])` → report; `normal(0,6.8,2)` added to report, clipped to `[2, 40]` → `target0`; `uniform(-.095,.095,2)` → drift; `+ normal(0,.04,2)` → estimated drift; `random((100,3))` → detector uniforms. **Checked by running:** replicating this order by hand equals `Worlds` for seed 2520000 in all five arrays.
Drift is per environment step (0.5 s), not per second: `target(t) = clip(target0 + drift*t, 1, 41)` (`:96-97`). `forecast` = `clip(report + estimated_drift*t, 0, 42)` (`:99-100`), so its clip bounds differ from the target's.

### 1.4 Radio traces (`mission.py:22-41`)
Seeded by `SeedSequence([seed, 701])`. For each of the 6 links, in `LINKS` order: `offset = rng.integers(0, 100)` then `shuffled = rng.permutation(100)`; `scattered` uses the first 25 of `shuffled`; `burst5`/`burst25` use `(offset + slots) % 100` with `slots = arange(L) + i*(L+11)`, `i < 25/L`. Both draws happen for every kind, so the stream position per link is the same for every kind (**checked by running** for `scattered`).
**Checked by running** on 2000 seeds: every link has exactly 25 blocked slots in `scattered`, `burst5`, `burst25`; 0 in `reliable`; 100 in `off`. Unknown kinds raise `ValueError`.
`Worlds.transmit` (`:67`) is False only for `off`, so `off` sends no bytes.

### 1.5 Step semantics (`Worlds.step`, `mission.py:125-192`), in order
1. `running = active.copy()` (`:126`).
2. Command = `DIRECTIONS[action]*SPEED`; geofence zeroes a component if `xy<2` and command<0, or `xy>40` and command>0 (`:127-130`).
3. `flight.advance` with inactive missions commanded zero (`:131`); then `t += 1` (`:132`).
4. Scan bookkeeping for running drones with action 8, using the **post-advance** positions (`:133-153`): duplicate counter, `own`, `team`, `team_stamp`, the 8-slot ring (`last_cells`, `last_stamp`, `last_slot`), and, if `event_radio`, eviction counts.
5. Radio delivery over each `LINKS` entry (`:155-178`): bytes sent `4 + 4*count` per link when running, transmitting and the ring is non-empty (**charged even if that slot is blocked**); bytes received only when delivered. Delivery is same-step: records scanned in step t are available to others from step t (**checked by running**). The receiver keeps the **max stamp per cell** (`np.maximum.at`, `:163`), so the cell-map interface loses the source and repeated visits. With `event_radio=True`, unseen records are also emitted once as `(mission, dst, src, cell, stamp)` events using a per-link watermark (`:164-178`).
6. Detection (`:179-180`): horizontal distance (altitude ignored) from post-advance position to `target()` (at the incremented `t`) `≤ RADIUS`, the drone is scanning, and `detectors[t-1, mission, drone] < .75`. Uniforms are pre-drawn per `(t, mission, drone)`.
7. Crash (`:181-183`): running and (contact, or any `z<.3`, or any xy `<-1` or `>43`), evaluated once at the **end** of the step. **Checked by running** (xy = −1.02 and 43.02 crash, −0.9 and 42.9 do not). In the fast model, a drone below 0.3 m that has recovered by the end of the step does not crash (a start at 0.05 m did not).
8. `detected &= ~crash` (`:184`): a crash on the same step cancels detection.
9. Reward `= -COST*running + detected - crash` (`:185`).
10. `time` set to `t` on detection only; `found`, `crashed` updated; finished on detection, crash or `t == HORIZON` (`:186-191`).

**OQ-3 resolved by running the old `step`:** detecting step reward = `+0.999` (cost paid), crash step = `−1.001` (cost paid), forced crash+detection gives `found=False`, reward `−1.001`. A detection at `t = 100` counts. `time` defaults to 100, so **crashes and misses are both scored at 100 steps (50 s)** in capped time. This matches the guide v1.1 definition (`q_t = 0` on crash steps; cost paid on every running step).

### 1.6 Scripted baselines (`mission.py`)
- `steer` `:212-215`: scan if `‖goal − pos‖ < 1.85`, else the direction with the largest dot product.
- `Sweep` `:218-228`: 21-point boustrophedon per 14 m strip, starting route x offset `14*a`; `next` advances on scan and wraps. This is B1.
- `greedy(world, radio)` `:195-209`: prior 8.5 m Gaussian (variance `8.5² + .11 t`), freshness decay 17, sector preference (1 / .47 or 0), `1/(1+.075 d)`. `radio=False` = "coordinated greedy", `True` = "radio-aware" (`experiment.py:15`). B2.

### 1.7 CEM policies (inference only)
All policies act on `w.remote` (delivered cell-map), `w.report`, `w.forecast`, own position/velocity and own scan history. `belief_update` additionally uses the public `w.estimated_drift` (`:35`). None reads `w.team`, the true target or true drift (checked by grep over all `*.py`: `w.team` is used by the simulator (`mission.py:50`, `:123`, `:143`), the fitted-Q state (`sequential_rl.py:28`) and the `coverage` metric (`experiment.py:75`); the true target and true drift by the simulator (`mission.py`), by `play` in `experiment.py:57,72` and by `show_pybullet.py:57,126`, the last two for replay recording and display).
- `local_search_rl.py:12-54` `LocalSearch` (6 params) is the base class; weights `results/local-search-weights.npz["weights"]` (6). It keeps its own decaying evidence map, detects newly received scans by `w.remote > last_remote`, and uses a report-based three-sector constraint; goals are re-chosen after a scan or at `t == 0`. `score` sectors use `w.report`, fixed at start, not the forecast.
- `transit_variant.py:8-26` `Transit` (8 params: 6 + lead + spacing); weights `results/transit-weights.npy`.
- `lookahead_search.py:12-31` `PathSearch` (11 params: 8 + midpoint, neighbour, time weights); weights `results/lookahead-search.npy`. Adds a midpoint path-gain and neighbour-footprint term.
- `belief_update.py:13-56` `BeliefSearch` (5 params); weights `results/belief-update.npy`, **plus `results/transit-weights.npy`** for its `base` (prior width, sector width, lead, spacing), a dependency the guide table does not list.
- `results/local-search-weights.npz` is not needed by any reproduction target. It is loaded for retraining and by older scripts (`transit_variant.py:32`, `phase_variant.py:20`, `drift_variant.py:74`, `evaluate_refinement.py:11`, `refinement_control.py:9`).
- **Shapes checked by loading:** transit (8,), lookahead (11,), belief-update (5,), local-search (6,).

### 1.8 Fixed scan (needed for the fourth target)
Not in the guide table. It is `sequential_rl.fixed` (`sequential_rl.py:79-85`), built from `Options` (`:19-41`) and `optimize_sweep.ReportSweep` (`optimize_sweep.py:13-30`): `FIRST[1]` from the start, `SECOND[1]` from step 40. `Options.state` (`:26-28`) uses `w.team`, but only in the fitted-Q policy; `fixed` never calls it.

### 1.9 Evaluation and bootstrap
- `optimize_sweep.run` (`:32-40`): `RADIOS[seed % 5]` with `RADIOS = ("reliable","scattered","burst5","burst25","off")` (`experiment.py:12`). Returns `found, crashed, time, returns` per mission. Closes the Bullet client.
- `literature_eval.py:14-16`: seeds 2520000–2520299, PyBullet, in 10 batches of 30 (`np.array_split`). Batching affects `BulletFlight` numerics (1.2), so ports must use the same batching to reproduce.
- `plot_literature.py:11-22`: paired, radio-stratified bootstrap: 10,000 resamples of 60 missions per radio stratum from `rng = default_rng(540)`; differences are `first − other` on found (pp) and capped time (×0.5 s).

## 2. What to leave behind
`experiment.py` and `continue_mappo.py` training (18 updates × 32 missions by default, `experiment.py:165-166`; built on `Worlds.features`), the one-off age, sender, packet, recovery, falsification, drift and phase scripts, and all other CSVs. From `results/*.csv` only `literature-{lookahead_search,belief_update,transit_variant,fixed}.csv` are needed as reproduction targets (to be copied to `docs/reproduction_targets/` in Phase 2).

## 3. Team-level state in the old MAPPO (guide §4.3 claim)
The guide says the old **actor** features include `w.team`. **The code does not support this** (see D1). `Worlds.features` (`mission.py:102-118`) uses own scans, delivered scans, forecast, position and time. Inverting `w.team` leaves the actor features unchanged (**checked by running**). `w.team` appears in the old **critic** (`mission.py:123`; also confirmed by running), and in the fitted-Q policy state (`sequential_rl.py:28`). `FUTURE_AGENTS.md` (repository root) says the "current policy" uses team-visible scan state; it names transit as its reference controller, but the code of the transit policy does not read `w.team` (1.7), so that statement is not supported by the code. The rule for the new project is unchanged: the new actors receive nothing team-level.

## 4. Discrepancies between the guide and the code

| ID | Guide | Code | Consequence |
|---|---|---|---|
| D1 | §4.3: old actor features include `w.team` | They do not; the old critic and fitted-Q state do | Keep the decentralization rule; do not describe the old actor as leaking |
| D2 | §4.1: "burst offsets prevent simultaneous link failure" | Offsets are random and independent per link. All six links are down together in 2.4e-4 of slots (scattered), 3.3e-4 (burst25); 0.65% of `burst25` missions have at least one such slot (2000 seeds). The code comment makes the same claim (`mission.py:33`) | Only a comment; port the code as is. Do not rely on the claim |
| D3 | §4.1 lists no fixed-scan code | It is in `sequential_rl.py`, `optimize_sweep.py` (1.8) | Port in Phase 2/4 for the fourth target |
| D4 | §4.1 gives one delivery interface; §6.2 needs `(source, stamp)` records | `remote` keeps only the max stamp per cell; records come from `event_radio=True` | Channel must provide record events internally for the beliefs; public `event_radio` flag affects only the API. Proposed OQ-9 |
| D5 | §8 G2 duplicate-scan rate: within 3 m and 10 steps | Old `duplicate`: same **cell**, `≤10` steps (`mission.py:136-137`) | New metric differs from old; do not compare them directly |
| D6 | §4.1 "distance ≤ 3.4" | Horizontal distance, measured post-advance, target at the incremented `t` | Belief update in §6.2 must use the post-advance scan position and `x_p(t)` after the increment |
| D7 | Physics rate and NumPy version | Old repo pins NumPy 2.5.4; this machine 1.26.3 | Possible numerics differences against the stored CSVs (see caveat) |

## 5. Reproduction targets (copied from `LITERATURE_EXPERIMENT.md` and checked against the stored CSVs)

PyBullet, seeds 2,520,000–2,520,299, `RADIOS[seed % 5]`. Recomputed from the stored per-mission CSVs (**checked by running**; the returns equal `found − crash − .001·time` exactly):

| Policy | CSV | Detections / 300 | Mean capped time | Crashes |
|---|---|---|---|---|
| Lookahead (CEM) | `literature-lookahead_search.csv` | 286 | 14.493 s | 0 |
| Miss-likelihood (CEM) | `literature-belief_update.csv` | 289 | 14.822 s | 0 |
| Transit (CEM) | `literature-transit_variant.csv` | 284 | 14.555 s | 0 |
| Fixed scan | `literature-fixed.csv` | 274 | 19.640 s | 0 |

Paired radio-stratified bootstrap (recomputed with the old seed 540): lookahead − fixed time `[−6.71, −3.58]` s, matching the old report; vs transit `[−1.36, +1.16]` s and vs miss-likelihood `[−1.80, +1.13]` s. Per-radio detections (reliable, scattered, burst5, burst25, off): lookahead 57/57/58/55/59, miss-likelihood 58/58/58/58/57, transit 57/55/59/56/57, fixed 55/53/55/55/56. Nothing was re-run on PyBullet in this phase.

Note on `off` versus `reliable` (60 missions per stratum, recomputed from the stored CSVs; detections then mean capped time of `off` minus `reliable`): lookahead 59 vs 57, −1.92 s; miss-likelihood 57 vs 58, +0.46 s; transit 57 vs 57, +0.11 s; fixed 56 vs 55, −2.18 s. The sign differs between policies. Different missions are in each stratum, so this is descriptive only and shows neither a benefit nor a lack of benefit from communication (guide §7.2 tests this properly).

## 6. Corrections added after Gate 1 (from QA reports r1 to r3)
- **`duplicate` (D5):** the old counter also counts a drone rescanning its own cell, and does not count several drones scanning one cell in the same step.
- **Batching (1.9):** "must use the same batching" is too strong. QA measured index effects of at most 3.1e-12 m over 30 steps and identical outcomes for one batch of 60 and for 20 single runs (transit and fixed only).
- **Contact:** drone-drone and drone-ground contact crash a mission only under PyBullet; the fast model has no collisions.
- **Types:** `returns` accumulates in float64 while `step` returns float32. Finished missions keep simulating with zero command and policies are still called on them.
- **NumPy (header, D7):** QA found scenario arrays, traces and fast-simulator outcomes identical under NumPy 1.26.3 and 2.5.4, and the PyBullet rows of all four targets reproduced under both.
- **Greedy (1.6):** the score also contains a `(1 - .93 * fresh)` factor (`mission.py:207`).
- **Imports:** the old policies import `torch` and `pybullet` transitively (`optimize_sweep.py:5-7`).
