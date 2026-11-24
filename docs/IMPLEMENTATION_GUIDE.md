# Credit-Aware MAPPO for Multi-Drone Search — Implementation Guide

> **Audience:** the coding agent (and humans) implementing this project.
> **Status:** living document. Version 1.1, 24 Nov 2026 (resolves OQ-1 to OQ-5; see §15).
> **Rule zero:** this project is built **gradually**. Each phase ends with a gate checked by the QA reviewer. Do not start a phase until the previous gate has passed. Each research change is implemented, tested and evaluated **on its own**, behind a config flag, before the next one starts.

---

## Table of contents

1. [Project in one page](#1-project-in-one-page)
2. [Working rules](#2-working-rules)
3. [Phase 0 — Learn MAPPO first](#3-phase-0--learn-mappo-first)
4. [Phase 1 — Audit the old repository](#4-phase-1--audit-the-old-repository)
5. [Phase 2 — New repository and environment](#5-phase-2--new-repository-and-environment)
6. [Phase 3 — Belief infrastructure](#6-phase-3--belief-infrastructure)
7. [Phase 4 — Baselines (must be finished before any new method)](#7-phase-4--baselines)
8. [Phase 5 — Gap-filling increments G1–G6](#8-phase-5--gap-filling-increments)
9. [Evaluation protocol](#9-evaluation-protocol)
10. [Research log and experiment records](#10-research-log-and-experiment-records)
11. [Formula reference](#11-formula-reference)
12. [Default hyperparameters](#12-default-hyperparameters)
13. [Known pitfalls](#13-known-pitfalls)
14. [Glossary](#14-glossary)

---

## 1. Project in one page

**Task.** Three quadrotors search a 42 × 42 m area for one drifting target within 100 steps of 0.5 s (50 s). The team gets a noisy reported position and a noisy drift estimate. Each step, a drone moves in one of 8 directions or scans. A scan covers radius 3.4 m and detects the target with probability 0.75 when in range (no false positives). Drones share scan records over a radio whose links lose slots at random (*scattered*) or in outages (*burst*) at the same average rate.

**Problem with vanilla MAPPO here.**

1. **Noisy reward.** The reward is +1 only when a scan happens to detect. Equally good scans get different rewards by luck, so advantages are mostly noise.
2. **Blind team credit.** All drones receive the same reward, so a drone that duplicated a teammate's scan is credited like the finder.
3. **Communication has no credit.** A message helps only through a teammate's later action, so its value never reaches the sender's gradient.
4. **The critic ignores the network.** A flat critic cannot see who can hear whom or how stale each drone's picture is.

**Our method (working name: CA-MAPPO, credit-aware MAPPO).** The MAPPO loss stays the same. We change what feeds the advantage:

| Gap | Increment | Change |
|---|---|---|
| Noisy reward | **G1** | Reward = expected detection probability `q_t` from the exact posterior; discount = `γ(1 − q_t)` |
| Blind team credit | **G2** | Individual difference credit `D_i = q_t − q_t^{−i}` |
| No comm credit | **G3** | Send/silent action + counterfactual communication credit `C_i` |
| Mixed signals | **G4** | Multi-head critic: one value head and one GAE stream per reward level |
| Critic ignores network | **G5** | Graph-attention critic with link states, message ages, belief gaps |
| Optimality guarantee | **G6** | Anneal individual and comm weights to zero over training |

**Research questions.**

- **RQ1 (this phase).** Does three-level credit with a network-aware critic make MAPPO find targets faster and more reliably, with fewer samples, than vanilla MAPPO, potential-field shaping and a COMA-style learned counterfactual?
- **RQ2 (later).** Under a hard byte budget, when is sending a missed scan worth it, and does a learned sender transfer to unseen channel and detector conditions?

---

## 2. Working rules

1. **Phases are sequential and gated.** Phase N+1 starts only after the QA reviewer marks Phase N as PASS in `docs/STATUS.md`.
2. **One change at a time.** Each increment (G1, G2, …) lives on its own branch (`feat/g1-expected-reward`), behind its own config flag, defaulting to *off*. Merging it must not change the results of any earlier configuration.
3. **Every change is an ablation.** Any configuration of the final method must be reproducible by toggling flags: `reward.expected_detection`, `credit.individual`, `credit.communication`, `critic.multi_head`, `critic.graph`, `credit.anneal`.
4. **Tests before experiments.** Each increment ships unit and invariant tests (listed per increment below) before any training run.
5. **Record everything.** Every experiment gets a record in `experiments/` (template in §10), including failed and null results. Never delete a negative result.
6. **Never tune on test seeds.** Seed ranges are fixed in `eval/splits.py` (§9). Training, validation and test ranges never overlap.
7. **Same budget, same seeds.** Methods are compared with the same environment-step budget and the same training seeds and evaluation missions.
8. **No silent drift.** If you change environment behaviour (physics, radio, scenario), bump `ENV_VERSION` and re-run the baseline table.
9. **Ask, don't guess.** If a spec here is ambiguous, write the question in `docs/OPEN_QUESTIONS.md` and pick the simplest reading, marked as provisional.

---

## 3. Phase 0 — Learn MAPPO first

**Goal:** understand PPO, GAE and MAPPO well enough to implement them from scratch and to explain why our changes act through the advantage.

### 3.1 Read

| Source | What to extract |
|---|---|
| Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv 1707.06347 | Clipped surrogate, value loss, entropy bonus, epochs and minibatches |
| Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, arXiv 1506.02438 | GAE recursion, bias-variance role of λ |
| Yu et al., *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (MAPPO), arXiv 2103.01955 | CTDE, centralized value input, value normalization, the implementation-detail list (clip 0.2, few epochs, large batches, parameter sharing, agent-specific global state, death masking) |
| de Witt et al., *Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge?* (IPPO), arXiv 2011.09533 | IPPO as a baseline |
| Huang et al., *The 37 Implementation Details of PPO* (ICLR blog track, 2022) | Practical details: advantage normalization, orthogonal init, gradient clipping, learning-rate annealing |

### 3.2 Core equations you must be able to write from memory

Policy ratio and clipped objective:

```
ρ_t = π_θ(a_t | o_t) / π_θ_old(a_t | o_t)
L_clip = −E[ min(ρ_t A_t, clip(ρ_t, 1−ε, 1+ε) A_t) ]
```

Full MAPPO loss (shared actor θ, centralized critic φ):

```
L(θ, φ) = L_clip + c_v · E[(V_φ(s_t) − R_t)²] − c_e · E[H(π_θ(·|o_t))]
```

GAE:

```
δ_t = r_t + γ V(s_{t+1}) (1 − done_t) − V(s_t)
A_t = δ_t + γ λ (1 − done_t) A_{t+1}
R_t = A_t + V(s_t)
```

Actors use the local observation `o_i`; the critic uses the global state `s` (training only). This is centralized training, decentralized execution (CTDE).

### 3.3 Deliverable and gate

- `docs/notes/mappo.md`: one-page summary in your own words, the equations above, and answers to these four questions:
  1. Why does the clip stop destructive updates?
  2. What does λ trade off in GAE?
  3. Why may the critic see global state but the actor may not?
  4. Where exactly would a different reward or discount enter the computation?
- **Gate 0:** QA confirms the notes are correct and complete.

---

## 4. Phase 1 — Audit the old repository

Repository: `https://github.com/sleimanelhajj/RL-Project.git` (active code in `drone-radio-flight/`). Clone it read-only into `third_party/old-repo/` or a sibling folder. **Do not copy it wholesale.**

### 4.1 What to extract

| Old file | What to take | Destination in new repo |
|---|---|---|
| `flight.py` | Vectorized quadrotor model: `MASS=0.45`, `GRAVITY=9.81`, `ARM=0.13`, `INERTIA=[0.008,0.008,0.014]`, `DT=0.025`, `TICKS=20` (20 × 0.025 = 0.5 s per env step), mixer, attitude/velocity controller in `update_motors`, integration in `advance` | `sim/physics/flight.py` (logic unchanged, add docstrings and type hints) |
| `bullet_flight.py` | PyBullet backend that reuses the same controller; `contact` flag; `close()` | `sim/physics/bullet_flight.py` (evaluation only) |
| `mission.py: radio_trace` | Loss traces: per directed link, exactly 25 of 100 slots blocked for `scattered`, `burst5`, `burst25`; `reliable` = none blocked; `off` = all blocked. Seeded by `SeedSequence([seed, 701])`. Burst offsets prevent simultaneous link failure | `sim/radio.py` |
| `mission.py: Worlds.__init__` | Scenario generation. **Preserve the RNG call order** to reproduce old missions: `rng = default_rng(seed)`; `report = rng.uniform([11,14],[31,30])`; `target0 = clip(report + rng.normal(0, 6.8, 2), 2, 40)`; `drift = rng.uniform(−0.095, 0.095, 2)`; `estimated_drift = drift + rng.normal(0, 0.04, 2)`; `detectors = rng.random((100, 3))` (pre-drawn detector uniforms) | `sim/scenario.py` |
| `mission.py: Worlds.step` | Step semantics: geofence (zero command pushing outward within 2 m of the edge); scan = action 8; detection if scanning, distance ≤ 3.4 and `detectors[t−1, i] < 0.75`; crash if z < 0.3, outside [−1, 43], or PyBullet contact; detection is cancelled by a crash on the same step; episode ends on detection, crash or step 100 | `sim/env_core.py` |
| `mission.py: Worlds.step` (radio part) | Each drone keeps a ring of its last 8 scan records (cell, stamp). Every step, for each directed link not blocked this slot, the **whole ring** is delivered and the receiver keeps the max stamp per cell. Bytes = 4 + 4 × records | `sim/radio.py` (as a `Channel` class) |
| `mission.py` constants | `DRONES=3`, `HORIZON=100`, `SIZE=42`, `CELL=3`, `GRID=14`, `ALTITUDE=4.0`, `RADIUS=3.4`, `SPEED=3.4`, `COST=0.001`, starts `[(12,8),(21,8),(30,8)]`, 9 actions (8 compass directions + scan) | `sim/constants.py` |
| `mission.py: Sweep, greedy, steer` | Scripted baselines | `baselines/scripted.py` |
| `local_search_rl.py`, `transit_variant.py`, `lookahead_search.py`, `belief_update.py` | CEM-tuned waypoint policies (**inference only**) and their weights `results/local-search-weights.npz`, `results/transit-weights.npy`, `results/lookahead-search.npy`, `results/belief-update.npy` | `baselines/cem_policies.py` + `baselines/weights/` |
| `optimize_sweep.py: run`, `literature_eval.py`, `plot_literature.py` | Evaluation loop and paired, radio-stratified bootstrap | `eval/` |
| `RADIO_EXPERIMENTS.md`, `RQ_ASSESSMENT.md`, `LITERATURE_EXPERIMENT.md` | Prior findings to cite in `docs/PRIOR_RESULTS.md` | `docs/` |

### 4.2 What to leave behind

- The custom MAPPO (`experiment.py`, `continue_mappo.py`): undertrained (18 updates × 32 missions) and built on hand-crafted features. Re-implement instead.
- One-off scripts: age, sender, packet, recovery, falsification, drift and phase variants.
- All `results/*.csv` except those needed as reproduction targets (copy those into `docs/reproduction_targets/`).

### 4.3 Facts the audit must confirm (write them in `docs/AUDIT.md`)

- Exact step order in `Worlds.step`: physics advance → time increment → scan bookkeeping → radio delivery → detection → crash → reward → termination.
- Evaluation assigns radio condition `RADIOS[seed % 5]` per mission in `run()`, with `RADIOS = ("reliable", "scattered", "burst5", "burst25", "off")`.
- The old actor features include team-level information (`w.team`). **The new actors must not receive it** (strict decentralization).
- Reproduction targets: the old literature holdout, PyBullet, seeds 2,520,000–2,520,299:

| Policy | Detections / 300 | Mean capped time | Crashes |
|---|---|---|---|
| Lookahead (CEM) | 286 | 14.49 s | 0 |
| Miss-likelihood (CEM) | 289 | 14.82 s | 0 |
| Transit (CEM) | 284 | 14.56 s | 0 |
| Fixed scan | 274 | 19.64 s | 0 |

- **Gate 1:** QA checks `AUDIT.md` against the old code, line by line for the items above.

---

## 5. Phase 2 — New repository and environment

### 5.1 Layout

```
drone-search/
  pyproject.toml            # python >= 3.11; numpy, torch, pettingzoo, gymnasium, pybullet, hydra-core or pyyaml, pytest
  configs/                  # one yaml per experiment; base.yaml holds defaults
  sim/
    constants.py
    scenario.py             # mission generation, RNG order preserved
    radio.py                # loss traces + Channel (ring buffers, delivery, bytes)
    env_core.py             # vectorized core: VecSearch(n_missions)
    env_pz.py               # PettingZoo ParallelEnv wrapper (single mission) for API compliance
    physics/flight.py, physics/bullet_flight.py
  belief/
    particles.py            # shared particle set + per-viewer weights (Phase 3)
    render.py               # particles -> 14x14 grids
  algos/
    buffer.py               # rollout storage with per-head rewards and discounts
    gae.py                  # GAE with state-dependent discount, multiple streams
    mappo.py                # actor, critic, update
    rewards.py              # G1-G3 credit terms
    critics.py              # flat CNN critic, multi-head, graph-attention
  baselines/
    scripted.py, cem_policies.py, weights/
  eval/
    splits.py, run_matrix.py, bootstrap.py, plots.py
  experiments/              # EXP-XXX.md records
  docs/
    IMPLEMENTATION_GUIDE.md, STATUS.md, AUDIT.md, OPEN_QUESTIONS.md, PRIOR_RESULTS.md, notes/
  tests/
```

### 5.2 Environment API

- `VecSearch(ids, radios, physics="fast", event_radio=False, comm_action=False)` holds N missions in NumPy arrays (the old design, kept for speed).
- `reset() -> obs` and `step(actions) -> obs, rewards, dones, info`.
- `info` exposes, **for training only**, the privileged quantities the critic and reward need: true target, drone positions, link-up matrix this step, scan events, delivered packets.
- `env_pz.py` wraps one mission as a PettingZoo `ParallelEnv` for API tests (`pettingzoo.test.parallel_api_test`). Training uses the vectorized core directly.
- Action space: `Discrete(9)` by default; with `comm_action=True` (G3), `MultiDiscrete([9, 2])` = (move/scan, silent/send).
- Determinism: same `ids` + same actions → bit-identical trajectories.

### 5.3 Gate 2

- Unit tests pass: radio loss counts per link = 25 for lossy conditions; `reliable`/`off` controls; geofence; crash rules; determinism.
- With scripted baselines, the new environment reproduces the old environment's per-mission outcomes **exactly** on 200 fast-simulator missions (same seeds, same radio). Any mismatch is a bug.

---

## 6. Phase 3 — Belief infrastructure

Both the baselines (MAPPO observations) and the new method (rewards, critic) need beliefs. Build them once, test them hard.

### 6.1 Shared particle set

Per mission, sample `N` particles (default 2048) from the **public** prior:

```
x0_p   ~ clip(report + N(0, 6.8² I), 2, 40)
d_p    ~ U(−0.095, 0.095)²
w0_p   ∝ N(estimated_drift − d_p ; 0, 0.04² I)      # condition on the public drift estimate
x_p(t) = clip(x0_p + d_p · t, 1, 41)                 # deterministic trajectories, same rule as the true target
```

Because trajectories are deterministic given `(x0_p, d_p)`, a miss observed at time `t_s` can be applied **exactly later**, when a delayed message arrives. No re-propagation is needed.

### 6.2 Viewers and weights

Keep one particle set per mission and **four weight vectors**: `global` (all scans, exact positions, training only) and one per drone (own scans + received records).

Miss update for a scan at position `z` at time `t_s`:

```
w_p ← w_p · (1 − P_d · 1[ ||x_p(t_s) − z|| ≤ R ])      with P_d = 0.75, R = 3.4
```

- `global` uses the exact scan positions of all drones, at the scan step.
- A drone's own scans use exact positions.
- **Received records carry only a cell index:** use the cell centre as `z`, at the record's stamp `t_s`. Apply each `(source, stamp)` record once (deduplicate retransmissions).
- Normalize after each update. When ESS < N/4, resample systematically and add small roughening noise (σ = 0.3 m on `x0`, 0.005 on `d`); log every resample event.

### 6.3 Rendering for networks

- `grid(viewer)`: 14 × 14 histogram of normalized weights at `x_p(t)`.
- Actor channels (per drone i):
  1. local belief grid;
  2. own position one-hot;
  3. own scan recency (decaying map);
  4. last-heard teammate positions with age (positions travel in packet headers if `event_radio`; otherwise leave this channel out);
  5. time `t/100` as a constant plane.
- Critic channels (B4–B7 and G1–G4): global belief grid; all three local grids; positions; time `t/100` as a constant plane.
- **Network channels, reserved for G5 only:** per-drone belief gap `TV_i = ½ Σ_c |b*(c) − b_i(c)|`, link-up matrix (3 × 3) and message-age matrix. No earlier configuration may receive them (OQ-5).

### 6.4 Gate 3: belief tests

- Weights sum to 1 after every update.
- **Exactness test:** with `N = 200,000` particles and no resampling, the posterior mass in a region after a fixed scan pattern matches a Monte Carlo estimate from 200,000 simulated missions conditioned on all-miss, within 1%.
- **Calibration test:** across 5,000 missions, the empirical detection frequency of scans equals the mean predicted `q_t` within the binomial 95% interval (see G1 test).
- **Delayed-update test:** applying a record late gives the same weights as applying it on time.
- **Information test:** a drone with radio `off` has a local belief that depends only on its own scans; with `reliable`, local and global beliefs differ only by cell-centre quantization.

---

## 7. Phase 4 — Baselines

**All baselines must be finished, evaluated and recorded before G1 starts.** They define what "better" means.

| ID | Baseline | Implementation | Purpose |
|---|---|---|---|
| B1 | Sector sweep (lawnmower) | Port `Sweep` | Simple coverage reference |
| B2 | Greedy, radio-aware greedy | Port `greedy` | Simple heuristics |
| B3 | CEM policies: transit, lookahead, miss-likelihood | Port inference + weights | Strongest non-RL reference |
| B4 | Vanilla MAPPO | Shared CNN actor on the local-belief observation; centralized CNN critic on the critic state; reward = env reward (+1 / −0.001 / −1); fixed γ; `comm_action=False` | **The main baseline we must beat** |
| B5 | IPPO | Same as B4, but the critic sees only the local observation | Is centralization helping? |
| B6 | MAPPO + potential shaping | B4 + `F = γΦ(s') − Φ(s)` with `Φ = −H(b*)` (entropy of the global belief) | Existing shaping approach (MPRS-style) |
| B7 | MAPPO + COMA-style counterfactual | B4 with a learned counterfactual baseline per agent (marginalize own action with the critic's Q) | Existing learned-credit approach |
| C0 | Communication controls | Every RL method evaluated under all 5 radio conditions; `reliable` and `off` are mandatory controls | Shows whether communication matters |

### 7.1 Baseline training budget

- B4–B7: at least 2 × 10⁶ environment steps (counted as mission-steps × drones / 3, i.e. joint steps), 5 training seeds each.
- Before claiming B4 is converged, run one longer budget (5 × 10⁶) for one seed and check the curve has plateaued.

### 7.2 Task difficulty check

The original task is near-saturated (CEM ≈ 95% detection). Add a **hard variant** (`scenario.difficulty: hard`): scan radius 2.4 m, report noise σ 9.0, and optionally 2 targets (episode ends when all are found). Run all baselines on both variants. If, on the hard variant, silence (`off`) is not clearly worse than `reliable` for B3, record it: communication cannot be shown to matter there.

### 7.3 Gate 4

- Ported B1–B3 reproduce the reproduction targets (§4.3) on PyBullet within ±3 detections out of 300 and ±0.3 s.
- B4–B7 training curves, final evaluation table and seeds are recorded in `experiments/EXP-baselines.md`.
- QA signs off on the PPO diagnostics: approx-KL < 0.03 on average, clip fraction 0.05–0.3, explained variance rising, entropy decaying smoothly.

---

## 8. Phase 5 — Gap-filling increments

Implement **in this order**: G1, G2, G3, G4, G5a, G5b, G6. Each increment follows the same cycle:

1. **Hypothesis** written in the experiment record.
2. **Implementation** behind a flag.
3. **Tests.**
4. **Pilot run** (1 seed, short budget) to catch bugs.
5. **Full run** (5 seeds, full budget).
6. **Evaluation** (§9).
7. **Decision:** keep, revise, or drop. Record it in `docs/STATUS.md`.

The final method is the stack of all kept increments.

### G1 — Expected-detection reward and survival discount

**Hypothesis.** Replacing the sampled detection reward with its expectation under the exact posterior reduces gradient variance and speeds learning, without changing the optimal policy.

**Definition.** For each mission step, with `S_t` the set of drones scanning at step t and `w*` the global weights *before* the step's miss update. On a crash step, set `q_t = 0`: the environment cancels detection when a crash happens on the same step. The crash keeps its −1 reward and ends the episode.

```
q_t   = Σ_p w*_p · [ 1 − Π_{i∈S_t} (1 − P_d · 1[ ||x_p(t) − z_i|| ≤ R ]) ]
r̃_t  = q_t − c                       (c = 0.001, paid on every running step including the detecting step; crash: r̃_t = −c − 1)
γ̃_t  = γ · (1 − q_t)
```

The product handles overlapping footprints exactly: two drones scanning the same spot detect with probability 1 − 0.25², not 2 × 0.75.

**Training rollout.** With `reward.expected_detection=true`, training episodes **do not terminate on actual detection**. They run as if every scan missed, until crash or step 100. Survival is carried by `γ̃_t`. Evaluation always uses real detection and real termination.

**GAE change.** Replace `γ(1 − done_t)` with `γ̃_t (1 − crash_or_timeout_t)` in both δ and the recursion.

**Why it is unbiased.** In the belief MDP, the original expected discounted return equals `E[Σ_t γ^t (Π_{k<t}(1 − q_k)) (q_t − c)]` (crash terms analogous), which is exactly the return under `r̃` and `γ̃`, because `Π_{k<t} γ̃_k = γ^t Π_{k<t}(1 − q_k)`. The Phase 1 audit must confirm the crash and step-cost semantics against the old `Worlds.step` (OQ-3). Same objective, same optimal policy, lower variance (Rao–Blackwellization of the detection coin flip).

**Tests.**
- Calibration: over many steps, the mean of the realized detection indicator equals the mean `q_t` (binomial interval).
- `q_t = 0` when nobody scans; `q_t` is in [0, 1]; monotone in the number of non-overlapping scans.
- The GAE implementation matches a hand-computed 5-step example with given `q_t` values.

**Measure.** Learning speed (steps to reach B1's detection rate), final detection and capped time, and gradient-variance proxy (variance of the policy-gradient estimate across independent rollout batches).

### G2 — Individual difference credit

**Hypothesis.** Per-drone marginal contributions improve credit assignment, reduce duplicate scans and speed learning.

**Definition.**

```
q_t^{−i} = q_t computed with S_t \ {i}
D_{i,t}  = q_t − q_t^{−i}
r_{i,t}  = w_T · r̃_t + w_I · D_{i,t}          (G2 alone: single critic head on the mixed reward)
```

**Properties to test.**
- A drone not scanning has `D_i = 0`.
- Two drones scanning the identical position split the overlap. Each D_i is below its solo value, and their sum is below `q_t`.
- A scan on an already-searched area (near-zero weight) gives `D_i ≈ 0`.
- Moving another drone's scan away from drone i's footprint (no overlap) leaves `D_i` unchanged; `D_i` changes only through overlap.

**Measure.** Duplicate-scan rate (scans within 3 m and 10 steps of a teammate's scan), coverage, learning speed, final metrics. Sweep `w_I ∈ {0, 0.5, 1}` with `w_T = 1`.

### G3 — Send/silent action and communication credit

**Hypothesis.** Rewarding messages by their effect on the receiver's decision teaches drones when communication is useful, improving search under lossy links at lower byte cost.

**Environment change.** `comm_action=True`: each step a drone chooses `send` or `silent`. If it sends and the link slot is open, the receiver gets the drone's newest unsent records (default payload: up to 2 records, compact format). Bytes = 4 + 4 × records.

**Definition (v1, myopic utility).** Let `U*(a, j)` be the expected detection mass under the **global** belief at the position drone j will occupy after action a:

```
U*(a, j) = P_d · Σ_p w*_p · 1[ ||x_p(t+1) − pos_j(a)|| ≤ R ]
```

For each message delivered from i to j at step t:

1. Compute drone j's observation with the message (`o_j`) and with that message removed (`o'_j`). Only the one-step counterfactual is needed: the local weights for j are rebuilt without that packet's records.
2. Run j's current actor on both, giving `π(·|o_j)` and `π(·|o'_j)`.
3. Score:

```
C_{i,t} = Σ_{j≠i} 1[m_{i→j} delivered] · ( Σ_a π(a|o_j) U*(a,j) − Σ_a π(a|o'_j) U*(a,j) ) − λ · bytes_{i,t}
```

Using expectations over the policy rather than sampled actions gives lower variance. **v2 (only if v1 is kept):** replace `U*` with the critic's team value of the counterfactual next state.

**Tests.**
- No delivery → `C_i = −λ·bytes` (cost only).
- A message the receiver's policy ignores (identical distributions) → contribution 0.
- A message that moves the receiver toward higher global mass → positive.

**Measure.** Detection, capped time, bytes sent, per radio condition. Compare against always-send and never-send controls with the same actor.

### G4 — Multi-head critic

**Hypothesis.** Separate value heads for each reward level give cleaner advantages than one critic on the mixed reward.

**Design.** The critic trunk is shared, with three heads: `V_T(s)` (team), `V_I(s, i)` (individual), `V_C(s, i)` (communication). Each head is trained on its own return with its own GAE stream; all streams use the same `γ̃_t`. The policy advantage is:

```
A_{i,t} = w_T · norm(A^T_t) + w_I · norm(A^I_{i,t}) + w_C · norm(A^C_{i,t})
```

Normalize each stream separately (per-batch mean and std) before mixing, so no stream dominates by scale. Value loss = sum of the three head losses.

**Tests.** With `w_I = w_C = 0`, results match G1 to within seed noise. GAE streams are computed independently (unit test with synthetic rewards).

### G5 — Network-aware critic (two steps: G5a features, G5b graph attention)

**Hypothesis.** A critic that sees the radio graph, message ages and belief gaps attributes value to links and messages more accurately, improving the communication credit and coordination.

G5 is split so that inputs and architecture are tested separately (OQ-5):

- **G5a — network features, same architecture.** Add the network channels (belief gaps, link-up matrix, message ages) to the existing CNN multi-head critic. Everything else is unchanged.
- **G5b — graph attention.** Keep the G5a inputs and replace the critic trunk with the graph-attention design below. Compared against G5a.

**G5b design.**
- Per-drone node features: CNN embedding of `[global grid, local grid_i, position_i]` plus scalars `TV_i`, time.
- Edge features `(j → i)`: link up this step, age of the newest record from j at i, bytes delivered.
- Two rounds of attention message passing (GAT-style, edge features in the attention logits), then the heads from G4.
- Global head reads the mean-pooled node embeddings.

**Tests.** Permutation equivariance: permuting drone order permutes outputs. With all links forced up and ages zero, the critic still trains (no NaNs).

**Measure.** Value-prediction error per head (explained variance), detection and time per radio condition, and specifically the burst25 vs scattered gap.

### G6 — Annealing

**Hypothesis.** Using individual and communication credit as early shaping and annealing them away keeps the speed-up while recovering the team-optimal policy.

**Design.** `w_I(k)` and `w_C(k)` decay linearly from their initial values to 0 between 30% and 80% of training updates; `w_T = 1` throughout.

**Measure.** Final performance with vs. without annealing; check no collapse after the weights reach zero.

### Stop conditions (apply to every increment)

- If an increment shows no improvement and no learning-speed gain across 5 seeds (bootstrap interval includes zero on all primary metrics), **record the null result**. Keep the flag in the code, set the default off, and move on.
- If an increment hurts, investigate for one iteration (bug check with QA), then drop it if the result stands.
- Never stack a new increment on top of an unexplained regression.

---

## 9. Evaluation protocol

### 9.1 Seed splits (`eval/splits.py`)

| Split | Seed range | Use |
|---|---|---|
| Train | 10,000,000 – 19,999,999 (sampled) | RL training missions |
| Validation | 20,000,000 – 20,000,999 | Model selection, early checks |
| Test (fast) | 30,000,000 – 30,000,599 | Final fast-simulator evaluation |
| Test (PyBullet) | 31,000,000 – 31,000,299 | Final physics transfer |
| Legacy | 2,520,000 – 2,520,299 | Reproduction of old results only |

The test splits are evaluated **once per frozen method**. Never select checkpoints on them.

### 9.2 Crossed radio design

Each test mission is replayed under all five radio conditions with identical target trajectories and detector draws. Report per condition. In statistics, treat a mission as the cluster: the five conditions of one mission are not independent samples.

### 9.3 Metrics

- **Primary:** mean capped time to first detection (misses scored at 50 s).
- **Secondary:** detection rate, crash rate, duplicate-scan rate, coverage, bytes sent and delivered (G3+), environment steps to reach B1 performance (sample efficiency).
- **Diagnostics:** approx-KL, clip fraction, entropy, explained variance per critic head, advantage std, resample count of the particle filter.

### 9.4 Statistics

- 5 training seeds per method. Report mean ± standard deviation across seeds, and the paired bootstrap over missions (resample missions as clusters, 10,000 resamples) for differences vs. B4.
- A gain claim requires the 95% interval of the paired difference to exclude zero **and** to hold in at least 4 of 5 seeds.
- Plots: learning curves (median and interquartile range over seeds), per-radio bar charts with intervals, duplicate-scan rate over training.

---

## 10. Research log and experiment records

### 10.1 `docs/STATUS.md` (always current)

```
| Phase / increment | State | Gate | QA verdict | Date | Record |
| Phase 0 MAPPO notes | done | Gate 0 | PASS | 2026-11-26 | docs/notes/mappo.md |
| G1 expected reward | running | — | — | — | experiments/EXP-007.md |
```

### 10.2 Experiment record template (`experiments/EXP-XXX.md`)

```markdown
# EXP-XXX: <short title>
- Date / author / git commit:
- Increment: (baseline | G1 | G2 | ...)
- Hypothesis:
- Config file + flags changed vs. parent experiment:
- Parent experiment (what this is compared against):
- Seeds (train) / evaluation split:
- Budget (env steps) / wall-clock:
## Results
- Table: metric | this | parent | paired diff [95% CI] | seeds agreeing
- Learning curve figure path:
- Diagnostics summary (KL, clip frac, EV, entropy):
## Interpretation
- Supported / not supported / inconclusive, and why
## Decision
- keep / revise / drop; next step
## QA
- Verdict and link to QA report
```

### 10.3 Decision log

Append every keep/drop decision with one line of rationale to `docs/DECISIONS.md`.

---

## 11. Formula reference

| Symbol | Meaning | Formula |
|---|---|---|
| `b*_t`, `w*` | Exact global posterior (training only) | Particle weights with all misses applied |
| `b_{i,t}` | Drone i's local belief | Particle weights with own + received misses |
| `q_t` | Team detection probability at t | `Σ_p w*_p [1 − Π_{i∈S_t}(1 − P_d·1[d_ip ≤ R])]` |
| `r̃_t` | Team (network) reward | `q_t − c` (− 1 on crash) |
| `γ̃_t` | Survival discount | `γ (1 − q_t)` |
| `D_{i,t}` | Individual credit | `q_t − q_t^{−i}` |
| `U*(a,j)` | Myopic utility of receiver action | `P_d Σ_p w*_p 1[‖x_p(t+1) − pos_j(a)‖ ≤ R]` |
| `C_{i,t}` | Communication credit | `Σ_j 1[deliv] (E_{π(·|o_j)}U* − E_{π(·|o'_j)}U*) − λ·bytes` |
| `A_{i,t}` | Final advantage | `w_T norm(A^T) + w_I norm(A^I_i) + w_C norm(A^C_i)` |
| `TV_i` | Belief gap | `½ Σ_c |b*(c) − b_i(c)|` |

---

## 12. Default hyperparameters

| Parameter | Value | Notes |
|---|---|---|
| Parallel missions | 256 | Vectorized core |
| Rollout length | full episode (≤ 100 steps) | |
| Advantage normalization | Per rollout batch, computed once per rollout; per stream in G4+ | Same rule for every method (OQ-2) |
| γ / λ | 0.995 / 0.95 | |
| PPO clip ε | 0.2 | MAPPO paper: 0.2 or lower |
| Epochs / minibatches | 5 / 1 | MAPPO-paper default; any change tuned on validation and applied to all methods (OQ-1) |
| Learning rate | 3e-4, linear decay | Adam, eps 1e-5 |
| Entropy coefficient | 0.01 → 0.001 | Linear decay |
| Value coefficient | 0.5 | Per head |
| Gradient clip | 10.0 (max grad-norm) | MAPPO-paper default (OQ-1) |
| Value normalization | PopArt or running mean/std | Per head |
| Actor | CNN (3 conv layers, 32 channels, 3×3) + MLP 128 + optional GRU 128 | Shared across drones, plus a drone-ID one-hot |
| Critic | CNN trunk as above, input includes `t/100` (OQ-4); G5b adds 2 GAT layers, 128 hidden | |
| Particles | 2048 | ESS-triggered resampling |
| `w_T, w_I, w_C` | 1, 0.5, 0.5 | Ablated |
| `λ` (byte cost) | 1e-5 per byte | Tune on validation only |
| Budget | 2e6 env steps | 5 seeds |

---

## 13. Known pitfalls

1. **Leakage into actors.** The actor must never see the global belief, true target, other drones' unreceived scans, or link states. Test this by perturbing privileged state and asserting the actor observation is unchanged.
2. **Double counting.** The communication benefit already appears in `q_t`. That is why G6 anneals `w_C`.
3. **Critic sees the true belief, not the true target.** Feeding target coordinates makes the value depend on luck again and breaks the G1 rationale.
4. **Particle degeneracy.** Deterministic trajectories plus many misses collapse the ESS. Monitor resampling and keep roughening small.
5. **Termination semantics.** G1 training rollouts do not end on detection; evaluation does. Do not mix them up in metrics code.
6. **Overlap handling.** Use the product formula for `q_t`, never a sum of per-drone probabilities.
7. **Seed hygiene.** Training must sample from the training range only. Assert this in code.
8. **Saturation.** If every method finds about 95% of targets, report the hard variant as primary for the comparison, and say so.
9. **Scale mismatch between streams.** Normalize each advantage stream before mixing.
10. **Old-repo assumptions.** Old actor features used team-level state, and old results mixed radio conditions per seed (`seed % 5`). The new evaluation replays every mission under all conditions.

---

## 14. Glossary

- **CTDE:** centralized training, decentralized execution.
- **GAE:** generalized advantage estimation.
- **Difference reward:** an agent's reward = global value minus global value without that agent; aligned with the team objective.
- **Belief MDP:** reformulation of a partially observable problem where the state is the belief; rewards can be written as expectations under the belief.
- **Rao–Blackwellization:** replacing a random quantity with its conditional expectation; same mean, lower variance.
- **ESS:** effective sample size of a weighted particle set, `1 / Σ w_p²`.
- **Burst vs scattered loss:** same 25% slot-loss rate, different temporal structure (long outages vs random drops).

---

## 15. Resolved open questions (v1.1)

| ID | Decision |
|---|---|
| OQ-1 | Use MAPPO-paper defaults: 1 minibatch, ε = 0.2, max grad-norm 10.0, 5 epochs. Any change is tuned once on validation and applied to all methods. |
| OQ-2 | Advantage normalization over the whole rollout batch, once per rollout, for every method; per stream before mixing in G4+. |
| OQ-3 | `q_t = 0` on crash steps; step cost paid on every running step including the detecting step; the unbiasedness identity includes `γ^t`. Audit confirms against old `Worlds.step`. |
| OQ-4 | Every critic receives a `t/100` plane. |
| OQ-5 | Network channels (belief gaps, link-up, message ages) are reserved for G5. G5 is split into G5a (features) and G5b (graph attention). |
