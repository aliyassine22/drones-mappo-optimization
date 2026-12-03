# Analysis: do the results come from RL, and what can the paper claim? (2026-12-04)

An independent, read-only analysis: no training, no Modal runs, and no project files changed. CPU checks ran on scratch copies with `DRONE_EVAL_LEDGER` pointed at a scratch file. Everything new here (N1–N6) is **exploratory and was not pre-registered**. Numbers marked (records) come from the QA-approved experiment records.

## Part 1: the headline results come from trained networks (RL)

### (a) Code path and evaluation headers
- `algos/train.py` `main` builds `Trainer`, runs `train`, and writes `final.pt` plus `done.json` (`final_sha256`).
- `algos/mappo.py`:
  - `Actor`: 3 conv layers (32 channels), a 128-unit layer and a 9-way head; 824,169 parameters.
  - `collect` samples actions from the actor's output on `actor_obs`.
  - `targets` computes the G1/G1-T reward and discount, then GAE with discount γ(1 − q_t).
  - `update` runs the PPO clipped surrogate (line 391) and the Adam step (line 424).
- At evaluation, `eval/rl_eval.py` `load_actor` → `ActorPolicy` picks each action from the actor's output, sampled or argmax. That is the only decision rule.

Every headline evaluation file has kind "rl", and its checkpoint sha256 equals the hash in the training run's `done.json`:

| run set | checkpoint hashes | local `final.pt` |
|---|---|---|
| exp002 G1 | match `done.json` | known truncated downloads; the intact copies are on Modal |
| exp008 G1-T | match `done.json` | matches, 4/4 |
| exp004 hard-task G1 | match `done.json`, 4/4 | not stored locally |
| exp006 mismatch G1 | the same hashes as the exp002 G1 checkpoints (same networks, only evaluated) | – |

### (b) The policies learned
Training logs, first 10 updates → last 10 updates:

| run set | found | entropy | mean KL | clip fraction | explained variance |
|---|---|---|---|---|---|
| G1 | 0.49–0.51 → 0.95 | 2.06–2.08 → 0.40–0.42 | 0.0041–0.0046 | 0.051–0.057 | → 0.99 |
| G1-T | 0.37–0.44 → 0.94–0.95 | 2.09–2.13 → 0.46–0.52 | 0.0042–0.0045 | 0.049–0.053 | → 0.98–0.99 |
| hard-task G1 | 0.27–0.30 → 0.71–0.73 | 2.05–2.11 → 0.57–0.62 | – | – | → 0.99 |
| B4 | 0.40–0.41 → 0.72–0.76 | 2.13 → 0.56–0.70 | 0.0052–0.0060 | 0.065–0.076 | → 0.44–0.51 |

Trained vs untrained actor: G1-T seed 0, validation split, sampled actions, CPU. The untrained actor has the same architecture with freshly initialised weights (seed 12345).

| actor | 5 missions × 5 radios | 25 missions × 5 radios |
|---|---|---|
| trained | 14.56 s, detection 1.000 | 15.51 s, detection 0.912 |
| untrained | 50.00 s, detection 0.000 | 45.40 s, detection 0.160 |
| stored GPU evaluation, same missions | 14.68 s | 14.05 s |

### (c) No privileged information
- `actor_obs` uses only the drone's own belief (viewers 1–3), plus its own position, its own scan recency, the time and a drone-ID one-hot.
- The global belief goes to the critic only (CTDE). The belief update never reads the true target.
- The leakage tests in `tests/test_belief.py`, `tests/test_g1.py` and `tests/test_g1t.py` pass.

### (d) Expected detection is a training-only reward
- `g1_step_q` and `expected_detection_terms` are called only inside `Trainer`. None of `eval/`, `sim/`, `belief/` or `baselines/` uses them.
- Evaluation uses real detection and real episode ends.

### (e) Learned vs scripted
- **RL:** B4–B7, G1, G1-T, G2.
- **Scripted:** B1, B2, B2r and B3. B3's six parameters are tuned offline by CEM, which is black-box tuning, not RL, and B3 does no online planning.
- All methods use the same hand-built Bayesian belief. The RL claim concerns the decision policy on top of that belief.

## Part 2: new exploratory numbers

**N1. Variance of the return.**
- Setup: the actor is fixed (G1-T seed 0), training split, 2 batches × 512 missions.
- "Sampled" is the B4-style return, which ends at the first real detection.
- "RB" is the expected-detection return that G1 and G1-T train on.

| objective | Var sampled / Var RB | means agree? |
|---|---|---|
| G1-T return | 101×, 129× | yes, within about 1 SE pooled |
| G1 return | 160×, 212× | yes, within about 1 SE pooled |
| G1, untrained actor | 7× | – |

- Per step, before detection, the variance ratio is 3.3–3.5×.
- This measures the variance of the **return**. It is not the gradient-variance measurement still owed.

**N2. Learned vs CEM-tuned** (two-level bootstrap, 4/4 seeds in every row):

| comparison | difference [95%] |
|---|---|
| G1-T − lookahead | −1.45 s [−2.05, −0.84] |
| G1-T − transit | −1.51 s [−2.15, −0.87] |
| G1-T − miss-likelihood | −2.36 s [−3.06, −1.68] |
| G1 − lookahead | −0.96 s [−1.55, −0.38] |

- Missions where G1-T is more than 1 s faster: 38.5%; ties: 36.4%; more than 1 s slower: 25.1%.
- Over found missions only, G1-T takes 10.76 s and lookahead 12.07 s. Most of the edge is faster finding, not fewer misses.

**N3. Where the learned policy wins** (G1-T − lookahead, standard task):

| target group | difference [95%] |
|---|---|
| 0–4 m | −1.19 s [−2.37, −0.08] |
| 4–8 m | −0.66 s [−1.49, +0.18] |
| 8–12 m | −1.14 s [−2.10, −0.21] |
| ≥ 12 m | −3.86 s [−5.63, −2.04] |
| near an edge (< 5 m) | −5.42 s [−7.13, −3.75] |

- G1-T is better on every radio condition (−1.22 to −1.78 s). The gap is largest with the radio off.

**N4. Hard task, G1 vs CEM.**
- Overall it is a tie: G1 − transit = −0.11 s [−1.19, +0.92], 2/4 seeds.
- G1 wins on near targets (−3.63 s vs transit) and edge targets (−3.42 s vs miss-likelihood).
- It loses at 8–12 m (+1.77 s vs miss-likelihood).
- Hard-task G1 had not plateaued: over the last 50 updates it was still improving by 1.5–2.7 s per 100 updates.

**N5. Seeds.**
- G1-T per-seed capped time: 12.79 / 12.53 / 12.67 / 12.26 s.
- Per-mission correlation between seeds: 0.72–0.80.
- Missions missed by all 20 runs: 2 for G1-T (4 seeds × 5 radios), against 17 for lookahead (5 radios).

**N6. Learning speed** (10-update moving average of training time):

| milestone | B4 | G1 / G1-T |
|---|---|---|
| reaches B4's final level (≤ 23 s) | 1.4–1.9e6 steps; one seed never | 0.51–0.58e6 steps |
| ≤ 20 s | never | updates 26–33 |

## Ranked contribution statements
1. **The expected-detection objective (G1) lifts MAPPO from greedy level to the best method.**
   - (records) −9.33 s on the standard task and −10.05 s on the hard task, 4/4 seeds.
   - N1: the return variance drops about 100–200×, with the mean unchanged.
   - Manjanna 2018 is the direct prior for the reward idea.
2. **Aligning training with the evaluation metric (G1-T) adds −0.48 s** (records), and the learned policy beats every CEM-tuned policy (N2, exploratory).
3. **A controlled negative result:** IPPO, entropy shaping, the COMA baseline and G2 do not lift MAPPO; removing the reward noise does.
4. (Supporting) Non-inferior to CEM under model mismatch; an honest communication null, plus the private-reports test bed.

## Suggested follow-ups
1. **Variance study, no training:**
   - split the variance reduction into its sources: the detection coin flip and the unknown target position;
   - add a critic-free gradient-variance ratio.
2. **G1-T as a general recipe:**
   - G1-T on the hard task;
   - G1-T on the private-reports variant;
   - an ablation of γ = 1 vs time cost.
3. **Archive:** before archiving, copy the intact G1 checkpoints from Modal.

## Reproduction
- Scratch scripts: `analysis.py`, `rbvar.py`, `speed.py`, `headers.py`. They are in the session scratchpad and are not stored in the repository.
- Untrained actor: replace `state["actor"]` with `Actor().state_dict()` after `torch.manual_seed(12345)`.
- N1: `Trainer(Config(**cfg, missions=512, device="cpu"))`, then one `collect()`. τ is the first step with environment reward > 0.5.
- N2–N5: `eval.bootstrap` (`two_level_difference`, `paired_difference`). Edge means min(target, 42 − target) < 5 m.
