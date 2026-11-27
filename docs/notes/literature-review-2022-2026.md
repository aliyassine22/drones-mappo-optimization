# Literature review, 2022–2026: credit-aware MAPPO for multi-drone search

Compiled 2026-11-25 from eight parallel web searches (one per cluster). Only papers from 2022 to 2026 are included. Every paper link was opened unless it is marked *unverified*. Several searches were rate-limited, and some MDPI pages returned 403. Treat each "gap" below as **not found in one search pass**, not as proven absent. Re-check before any novelty claim.

## Summary: novelty threat per gap

| Gap | Closest 2022–2026 work | Threat | What still looks open |
|---|---|---|---|
| G1 expected-detection reward + survival discount | Ewers et al. 2025 (reward = newly seen probability mass, single drone); Terminator, NeurIPS 2022 (discount = 1 − termination prob.) | Low–medium | Exact-posterior expected detection framed as Rao-Blackwellization in MARL, with a variance measurement, combined with γ(1−q_t) and lossy shared records |
| G2 analytic difference credit | CORA 2025, GPAE AAMAS 2026, STACCA 2025, SHAQ NeurIPS 2022 (all learned or Q-free estimators) | Low–medium | D_i computed exactly from the posterior with no learned Q; difference credit to penalise duplicate scans in search |
| G3 send/silent + comm credit | **MUTE 2026** (counterfactual message value, learned, prunes sends); SeqComm-DFL 2026; ET-MAPG 2025 (learned send trigger on MAPPO) | **Medium–high** | Per-receiver credit = change in expected detection under the exact posterior minus a byte price; lossy/burst channel; "is a missed scan worth sending" |
| Lossy comms / RQ2 | AgentComm-Bench 2026 (one Gilbert-Elliott test); Value-Aware MARO, IROS 2026 (i.i.d. drops, lists burst loss as future work); CDCMA 2026 (zero-shot to unseen delays) | Low–medium | Scattered vs burst-5 vs burst-25 at **equal 25% average loss**; zero-shot to unseen burst lengths |
| G4 multi-head critic | IRAT, ICML 2022 (team + individual reward in MAPPO); GCR-PPO 2025; PAPO 2026; GDPO 2026 | Low–medium | Three levels including a comm stream, one GAE per level, per-stream normalisation in MAPPO |
| G5 network-aware critic | **DG-MAPPO 2026** (distributed GAT in MAPPO under constrained comms); TGCNet AAAI 2025; MAT NeurIPS 2022 | Medium–high for G5b, low for G5a | Link-up matrix, message age and belief gap TV_i as critic inputs (G5a); these as GAT edge features (G5b) |
| G6 annealing | DAE, ICML 2022 (shaping bias in MAPPO); PBIM 2024; ADOPS ICML 2025; ARMS 2026 | Low | Annealing individual and comm weights to 0 with team weight fixed at 1 |
| Domain | BSR-MAPPO 2026 (belief-aware MAPPO for multi-UAV search); ETS-MAPPO 2024; HOCCA 2026 (*unverified*) | Medium | Particle-filter belief + drift prior + lossy scan-record radio + credit-aware critic + honest comparison with scripted planners |

## Papers with code (the reusable part)

| Paper | Year / venue | Code | License | Use for us |
|---|---|---|---|---|
| HARL (HAPPO, HATRPO) | 2023, JMLR 2024 | https://github.com/PKU-MARL/HARL (~965★) | MIT | Strong MAPPO-family baseline with agent-specific advantages |
| MAPPO reference (on-policy) | — | https://github.com/marlbenchmark/on-policy (~2.1k★) | MIT | Reference implementation |
| EPyMARL | — | https://github.com/uoe-agents/epymarl (~742★) | Apache-2.0 | Base used by several comm papers |
| IRAT | ICML 2022 | https://github.com/MDrW/ICML2022-IRAT (~39★) | not shown | Team + individual critics in MAPPO (G4 comparison) |
| DAE | ICML 2022 | https://github.com/liyheng/DAE | MIT | Shaping bias analysis in MAPPO (G6) |
| Value-Aware MARO | IROS 2026 | https://github.com/robust-comm-marl-IROS2026/Value-Aware-Prediction-Under-Communication-Loss | Apache-2.0 | MAPPO with `comm_p` dropout; lossy-comm baseline |
| CommFormer | ICLR 2024 | https://github.com/charleshsc/CommFormer (~60★) | Apache-2.0 | Gated communication baseline (MAT-based) |
| MAT | NeurIPS 2022 | https://github.com/PKU-MARL/Multi-Agent-Transformer (~523★) | not shown | Transformer critic reference |
| TGCNet | AAAI 2025 | https://github.com/ZhuohuiZhang/TGCNet | none declared | Reference only |
| SHAQ | NeurIPS 2022 | https://github.com/hsvgbkhgbv/shapley-q-learning | not shown | Shapley credit reference |
| BSR-MAPPO | RAS 2026 (pending) | https://github.com/choiaidrone/belief-aware-graph-token-mappo | MIT | Closest domain code: belief-aware MAPPO for UAV search |
| SAREnv | Drones 2025 | https://github.com/namurproject/SAREnv (~30★) | MIT | Scripted SAR baselines and metrics |
| Terminator | NeurIPS 2022 | https://github.com/guytenn/Terminator | MIT | GAE with a state-dependent (1−p) discount (G1) |
| GCR-PPO | 2025 | https://github.com/humphreymunn/GCR-PPO | BSD-3 | Multi-head critic wiring reference (G4) |

No official code was found for MUTE, SeqComm-DFL, ET-MAPG, CORA, GPAE, STACCA, DG-MAPPO, AgentComm-Bench, CDCMA, PAPO, GDPO or ETS-MAPPO.

## Per-cluster detail

### G1: expected-detection reward
- **Ewers, Anderson, Thomson**, *DRL for time-critical wilderness SAR with drones*, Frontiers in Robotics and AI 2025 (arXiv 2405.12800, 2024). Single drone, reward = newly seen probability mass Δp_t. This is the nearest idea to q_t, but the target is static and there is no MARL. No code.
- **ETS-MAPPO** (Liao et al.), Sensors 2024. MAPPO with a Bayesian probability map; reward = discovery threshold + entropy reduction. No code.
- **Reinforcement Learning with a Terminator** (Tennenholtz et al.), NeurIPS 2022. State-dependent discount 1 − p_terminate inside GAE. Code, MIT.
- **Che, Vasan, Mahmood 2023**, *Correcting discount-factor mismatch in on-policy PG*. PPO drops γ^t from the state distribution; this matters once γ̃ = γ(1−q_t).
- **Ribera Borrell et al. 2025**, *RL with random time horizons*. Policy-gradient theory for policy-dependent stopping.
- **PERLA** (Jafferjee et al.), 2022. Variance reduction for rare reward events, done in the critic instead of the reward.
- **Rizvi & Boyle 2026**, *Hybrid belief-RL*. Belief-derived information reward for multi-UAV, using SAC.

### G2: counterfactual / difference credit
- **CORA** 2025: core-based allocation of advantage from coalition marginals (learned Q). The strongest modern alternative to COMA.
- **GPAE**, AAMAS 2026: per-agent GAE without Q. A drop-in credit baseline.
- **STACCA** 2025: counterfactual advantage designed for MAPPO's V-critic; notes that COMA baselines clash with a V-critic. Relevant to how B7 is built.
- **HARL / HAPPO** 2023: sequential agent-specific advantages; maintained code.
- **SHAQ**, NeurIPS 2022, and the Wang 2024 thesis (SMFPPO): Shapley credit with learned critics.
- **Agent Importance** (Mahjoub et al.) 2023: difference-reward contribution correlates strongly with Shapley. With 3 agents, exact Shapley needs only 8 coalitions, so it is a cheap ablation against D_i.

### G3 / RQ2: communication credit
- **MUTE** (Zuo et al.) 2026: counterfactual message value from masking a message for all receivers; prunes low-value sends; 80–90% bandwidth cut. **Main scoop risk.** It differs from G3: learned and return-based, with no lossy channel.
- **SeqComm-DFL** 2026: message value = receiver decision quality (Stackelberg); SMAC and healthcare.
- **ET-MAPG / AET-MAPG** 2025: learned event-trigger send head for IPPO/MAPPO. A natural learned-sender baseline (reimplementation needed).
- **Communication-Constrained Priors** (Yang et al.) 2025: lossy vs lossless message effect estimated with mutual information, added to the reward.
- **CLOVER** 2026: mixer conditioned on a stochastic wireless-channel graph.
- **VIL2C** 2025: value-of-information ranking of delayed messages.
- **CommFormer**, ICLR 2024; **AsynCoMARL**, AAMAS 2025; **TGCNet**, AAAI 2025: learned graphs and gates, no credit.

### Lossy / delayed communication
- **AgentComm-Bench** 2026: includes cooperative zone search; No-Comm recall 20.7% vs Full-Comm 26.8%; one Gilbert-Elliott experiment. It confirms that communication gains in search can be small.
- **Value-Aware MARO**, IROS 2026: MAPPO/IPPO with i.i.d. drops, including p = 0 blackout; temporally correlated loss is listed as future work. Code, Apache-2.0.
- **CDCMA** (Gao et al.) 2026: train on easy delays, zero-shot on harder ones. A protocol to copy for unseen burst lengths.
- **DACOM**, AAAI 2023; **Decoupled Delay Compensation** 2026; **ADMAC**, AAAI 2024; **MA3C** 2023: delay or corruption, not loss.

### G4: multi-head critic
- **IRAT**, ICML 2022: team and individual reward in MAPPO, two critics. The one to cite and differentiate.
- **GCR-PPO** 2025: multi-head critic with one advantage per objective, mixed by gradient surgery.
- **PAPO** 2026: additive advantage mixing can flip the primary sign; priority-preserving fusion.
- **GDPO** 2026: normalise each reward stream before combining, otherwise combinations collapse.
- **Reward-wise value estimation**, ICML 2026 workshop: shared trunk with one head per reward has lower irreducible error.

### G5: network-aware critic
- **DG-MAPPO / D-GAT** 2026: distributed graph attention inside MAPPO under constrained communication. Must be cited; read the full text for whether it models staleness.
- **TGCNet**, AAAI 2025; **MAT**, NeurIPS 2022; **Graph-Attentive MAPPO** 2025; **MDGAM** 2026.
- With 3 agents there are only 6 directed edges, so a flat critic with link, age and TV features (G5a) carries nearly the same information as a GAT. G5b is best treated as an ablation.

### G6 and B6: shaping and annealing
- **DAE**, ICML 2022: bias introduced by credit shaping in MAPPO, with a GAE-like trade-off estimator.
- **PBIM** 2024 and **ADOPS**, ICML 2025: optimality-preserving shaping forms. A provable alternative to annealing.
- **ARMS** 2026: policy invariance adapted to MARL through best-response sets.
- **Dynamic reward shaping framework** (Bahrpeyma) 2026: guarantees need a time-invariant potential; critics and normalisation can break them.
- Annealing is defensible but heuristic. G6 should claim recovery of the team objective at the end of the schedule, not invariance during training.

### Domain: multi-UAV search
- **BSR-MAPPO** 2026: belief-aware MAPPO with a Dempster-Shafer map and IMM-KF; compared with GAT-MAPPO. MIT code.
- **ETS-MAPPO** 2024: compared only with other MARL methods, not planners.
- **HOCCA** 2026 (*unverified*, PDF unreadable): hierarchical MARL, selective communication, Bayesian information state. Check by hand.
- **MPRS-MAPPO**, Drones 2025 (*unverified*, 403): multi-potential-field shaping for dynamic target search. Check by hand; overlaps B6.
- **Shrinking POMCP** 2024: planner baseline for belief-space search.
- **SAREnv**, Drones 2025: benchmark with scripted baselines and metrics.
- **Wu et al.**, MRS 2023: learned filter feeding MARL for sparse detections.
- No paper in this pass reported scripted planners beating MARL on the same belief. Most compare MARL only with MARL.

## What this means for the project

1. **Strongest novelty:**
   - G1: an exact Rao-Blackwellized reward with a measured variance reduction.
   - G2: analytic D_i with no learned Q.
   - RQ2: burst vs scattered loss at an equal average rate.
   - G5a: link, age and belief-gap features in the critic.
2. **Biggest risks:**
   - G3 overlaps with MUTE and ET-MAPG.
   - G5b overlaps with DG-MAPPO.
   - The weak comm-vs-silence gap is a known pattern (AgentComm-Bench), and it matches this project's old results.
3. **Baselines to consider adding:**
   - Stronger than COMA: HAPPO (HARL code), GPAE, CORA.
   - Senders: ET-MAPG-style learned send trigger, MUTE-style learned message value, always/never/send-if-novel controls.
   - Rewards: Ewers Δp reward, ETS-MAPPO reward.
   - Comm loss: a Value-Aware MARO-style dropout predictor.
4. **Method corrections from the literature:**
   - Apply the Che 2023 discount correction with γ(1−q_t).
   - Normalise each advantage stream before mixing (GDPO), and consider priority-preserving mixing (PAPO).
   - For G6, claim objective recovery, not invariance, and add fixed-weight, abrupt-removal and potential-based ablations.
5. **Evaluation practices to adopt:**
   - No-Comm and Full-Comm anchors, plus a blackout condition.
   - Train on some channels and test zero-shot on unseen burst lengths.
   - An age-of-information metric.
   - Belief entropy over time.
   - Overlap / duplicate-scan rate.
6. **Learned vs scripted gap:** ideas from the domain papers are behaviour cloning or a KL penalty toward CEM, a hybrid where the policy picks the sector and a planner executes it, and a curriculum on drift and noise. Each would be a separate, flagged change under the project's one-change-at-a-time rule.

## To verify by hand
- HOCCA (JIMO 2026) and MPRS-MAPPO (Drones 2025): pages could not be opened.
- MUTE and DG-MAPPO full texts: confirm how close they are to G3 and G5b.
- Venues of 2025–2026 arXiv preprints and last-commit dates of all repos.
- Google Scholar and the AAMAS, ICML, NeurIPS and ICLR 2023–2026 proceedings, for papers this pass missed.
