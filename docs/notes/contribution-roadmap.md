# Contribution roadmap (2026-11-25)

Built from three parallel reviews:
- an Opus novelty check of G1–G6 against prior work, including pre-2022 foundations;
- a survey of algorithms not yet used for belief-based multi-drone search;
- a survey of MAPPO/PPO optimisations, checked against our code.

See also [literature-review-2022-2026.md](literature-review-2022-2026.md) and [implementation-analysis-2026-11-25.md](implementation-analysis-2026-11-25.md). Items marked *unverified* could not be opened and must be checked by hand.

## 1. Are we adding a contribution? Verdict per idea

| Idea | Closest prior work | Verdict | What is ours |
|---|---|---|---|
| G1: expected-detection reward + survival discount | Romoff et al. 2018 (reward estimator for variance), Terminator NeurIPS 2022 (discount = 1 − p_terminate), Ewers 2024/25 and POS-DQN 2024 (*unverified*), both single-agent probability rewards | **Incremental, but the strongest piece** | Exact, closed-form expectation over the particle posterior, with overlapping scan footprints, inside multi-agent MAPPO; unbiased replacement of the sparse return; a measured variance drop |
| G2: per-drone difference credit | **Dr.Reinforce** (Castellini et al., AAMAS 2021 / NCA 2022) does analytic difference rewards with no learned Q on a multi-rover task; Tumer & Agogino rover work | **Principle already done; application incremental** | Applied to an expected (belief) reward inside PPO/MAPPO with GAE. Our "remove the scan" form is **biased**: add Dr.Reinforce's unbiased aristocrat form, or call it shaping removed by G6 |
| G3: send action + message credit | **SCoUT 2026** (send action, per-receiver counterfactual, PPO, learned critic), Jaques 2019, MUTE 2026, HOCCA 2026 (*unverified*) | **Incremental, highest scoop risk** | Value from the exact posterior instead of a learned critic, a byte price, lossy burst links |
| G4: multi-head critic | HRA 2017, IRAT 2022 | Incremental (engineering) | A third, communication stream with per-stream normalisation |
| G5a: link / age / belief-gap critic inputs | DG-MAPPO 2026 (none of these features) | **Novel but minor** | The posterior TV gap as a critic feature |
| G5b: GAT critic | DG-MAPPO 2026, SIGN-MAPPO 2026 | Incremental | Edge features; doubtful gain with only 6 edges |
| G6: anneal helper weights | DAE 2022, PBIM 2024, ADOPS 2025 | Standard practice | Only claim: the team objective is recovered at the end |

**No paper does our whole method.** The contribution is the *pipeline*, not any one formula:

> When the team's belief is an exact Bayesian posterior, MAPPO's credit at every level (team, per-drone, per-message) can be computed in closed form instead of learned. This gives an unbiased Rao-Blackwellized team reward with a survival discount, exact per-drone credit and exact per-receiver message credit. We show it lowers policy-gradient variance and speeds learning in multi-drone search for a drifting target over burst-loss and scattered-loss radios.

**Claims to avoid:**
- "first difference reward without a learned Q"
- "first counterfactual message credit" or "first send action with counterfactual credit"
- "first multi-head critic"
- "novel survival discount"
- "novel expected-reward variance reduction"
- "network-aware graph critic" as a headline

**Use instead:**
- "exact, closed-form, posterior-derived"
- "unbiased replacement of the sparse detection return"
- "extends Dr.Reinforce to belief rewards in MAPPO"

**Must read in full before writing:** HOCCA (JIMO 2026), the only threat that remains unchecked. Also SCoUT, Dr.Reinforce and MPRS-MAPPO.

## 2. Roadmap

Each step is one change on its own branch and flag, following the repo's one-change rule. Steps marked *(owner)* need the project owner's decision or the experiment hold lifted.

### Stage 0: a stronger, fair base (applied to every method)
All later comparisons share this frozen base: one config file and one commit.

| # | Change | Why | Cost |
|---|---|---|---|
| 0.1 | **Action masking** in the env interface: no moves into the geofence; optionally no scan where nothing is plausible | Fewer wasted actions; it helps every learned method equally. COMA must marginalise over legal actions only | S |
| 0.2 | **One pre-registered tuning round** *(owner)*: settle B vs E (4 minibatches, lr 1e-3), plus an EMA value norm and separate actor/critic gradient clipping | EXP-000 changed its selection rule after the results; Gate 4's clip band favours E; these are MAPPO best practice | S |
| 0.3 | **Diagnostics**: per-component gradient norms, entropy floor, feature rank | To spot collapse and keep the comparisons honest | S |
| 0.4 | **Safety fixes**: once-only test-split guard; explicit `--actions sampled|mode` (OQ-15); validate flag names | Prevents silent mistakes | S |
| 0.5 | **Communication-gap check** *(owner)*: B3 `off` vs `reliable` on the hard variant, with a pre-registered threshold | Decides whether Stage 3 is worth doing at all | S (minutes of compute) |

### Stage 1: baselines on the frozen base (comparison set)

| Method | Status | Role |
|---|---|---|
| B1 sweep, B2 greedy, B3 CEM | In the repo | Scripted references (CEM is the bar to beat) |
| B4 MAPPO, B5 IPPO | In the repo | Main learned baselines |
| B6 MAPPO + entropy shaping | In the repo | The prior-work reward-shaping approach (ETS-MAPPO / MPRS style) |
| B7 MAPPO + COMA credit | In the repo | Learned credit. Note it also changes the critic and estimator |
| **B8 HAPPO** (HARL code, MIT) | **New** | **An algorithm not yet used for belief-based search**; sequential agent updates |
| **B9 GPAE-style per-agent advantage** | **New** (reimplementation) | A stronger learned-credit baseline than COMA |
| B10 MAT (Multi-Agent Transformer) | Optional | Second untried algorithm; its code has no license, so reimplement |

Settings: 5 seeds, 2 difficulty variants, all 5 radios, paired bootstrap. About 11–14 h for B4–B7 on a GPU laptop, plus about 3 h per extra learned baseline.

### Stage 2: core contribution (paper 1), exact credit
1. **G1a: expected-detection reward, real termination.** Already unbiased; this is the multi-drone extension of the Ewers-style reward.
2. **G1b: survival discount γ(1−q_t), rollouts past detection, survival weighting S_t.** This is the full Rao-Blackwellized version. Log gradient variance against B4 and G1a.
3. **G2: exact per-drone credit**, in two variants:
   - default-action (remove the scan), which is biased;
   - aristocrat utility (expectation over the drone's own policy, Dr.Reinforce-style), which is unbiased.

   Run exact 3-agent Shapley (8 coalitions) as an ablation. Track scan rate, because D_i ≥ 0 rewards scanning.
4. **G4: multi-head critic**, with per-stream normalisation.
5. **G6: annealing**, with fixed-weight, abrupt-removal and potential-based arms.

Evidence: learning curves (sample efficiency), final time-to-detect and detection rate, gradient-variance measurements, and ablations by flag.

### Stage 3: communication (paper 2, only if Stage 0.5 shows communication matters)
1. **G3a:** send/silent action on the team reward, with always, never and send-if-novel controls.
2. **G3b:** exact per-receiver message credit with a byte price, compared with a **SCoUT-style learned-critic** credit. This is the direct comparison against the closest 2026 rival.
3. **G5a:** link-up, message-age and belief-gap critic inputs. Run G5b (GAT) only as an ablation if G5a helps.
4. Report burst vs scattered loss at equal average loss, and test on unseen burst lengths.

### Stage 4: closing the gap to the CEM planner (separate track)
Learned MAPPO (~22 s) is behind CEM (~15 s). These are new algorithms in this setting, and each is a separate flagged increment:
1. **Egocentric belief encoder:** re-centre the 14×14 belief on each drone and add coordinate channels. Ablate it on all methods; if adopted, it becomes part of the base.
2. **Imitation, then RL:** behaviour-clone the CEM planner into the MAPPO actor, then fine-tune with a decaying KL anchor (PIRLNav-style, 2023). This is the most likely route to beating CEM. No search paper found reports it for belief maps.
3. **Learned proposal for CEM:** use the trained actor as CEM's sampling distribution, a planning + learning hybrid.

Skip: MAZero (GPL, SMAC-specific), diffusion/flow policies (9 discrete actions), new QMIX variants (already used as a baseline elsewhere), LLM coordination, RND-style bonuses (they confound B6), SPO/PPG (little evidence for our setting).

## 3. Order of work

| Step | Work | Depends on |
|---|---|---|
| 1 | Stage 0.1, 0.3, 0.4 (code only) | — |
| 2 | Stage 0.2 tuning round, 0.5 communication check | Owner lifts the hold |
| 3 | Stage 1 baselines B1–B9 | Step 2 |
| 4 | Stage 2: G1a → G1b → G2 → G4 → G6 | Step 3 |
| 5 | Stage 3: G3a → G3b → G5a | Step 2 shows communication matters |
| 6 | Stage 4: egocentric encoder, BC→RL, CEM proposal | Step 3; can run in parallel with step 4 |
| 7 | Test split, once, on frozen methods | All of the above |
