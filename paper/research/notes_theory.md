# Research notes: foundations, credit assignment, variance reduction, shaping

Checked 2026-11-28 against the arXiv API, Crossref, and the PMLR, NeurIPS, JMLR and AAMAS (IFAAMAS) pages, plus publisher or library records for books. DBLP was not reachable (the search API rate-limited every request), so venue data comes from the publisher pages listed below. Bib entries are in `research/refs_theory.bib`. Nothing below is marked UNVERIFIED. One candidate was left out because it could not be verified (see the end).

**Key change:** `wolpert2002difference` is now **`wolpert2001difference`**. The canonical difference-utility ("wonderful life utility") paper is Wolpert & Tumer, *Advances in Complex Systems* 4(2–3), **2001**. `agogino2008difference` keeps its key: JAAMAS 17(2), 2008, is correct.

## PPO / MAPPO foundations

| key | summary | relevance | verified at |
|---|---|---|---|
| schulman2017ppo | Introduces PPO's clipped surrogate objective, which allows several epochs of minibatch updates per rollout. arXiv only. | The base optimiser; clip 0.2, 5 epochs, 4 minibatches. | https://arxiv.org/abs/1707.06347 |
| schulman2016gae | GAE: an exponentially weighted sum of TD residuals that trades bias for variance with λ. ICLR 2016. | The advantage estimator (λ = 0.95). G1 changes the per-step discount inside GAE to γ(1 − q_t). | https://arxiv.org/abs/1506.02438 ; https://mlanthology.org/iclr/2016/schulman2016iclr-high |
| yu2022mappo | Shows that MAPPO with a centralised value function is competitive with off-policy MARL on MPE, SMAC, GRF and Hanabi. NeurIPS 2022 Datasets & Benchmarks, vol. 35, pp. 24611–24624. | Basis of B4 and of every learned method. (The arXiv title has a comma: "Cooperative, Multi-Agent Games"; the proceedings title has none.) | https://proceedings.neurips.cc/paper_files/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract-Datasets_and_Benchmarks.html |
| dewitt2020ippo | Independent PPO with local critics matches or beats centralised methods on hard SMAC maps. arXiv only. | Basis of B5 (IPPO, local critic). | https://arxiv.org/abs/2011.09533 |
| huang2022ppo37 | Catalogue of PPO implementation details (advantage normalisation, gradient clipping, LR annealing and others). ICLR Blog Track, 25 Mar 2022. | Justifies the implementation choices (linear LR decay, grad-norm clip, advantage normalisation). | https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/ |
| zhong2024harl (new, 2022+) | HARL: heterogeneous-agent trust-region and mirror learning (HATRPO, HAPPO) with sequential agent-specific advantages and monotonic-improvement guarantees. JMLR 25(32):1–67, 2024. | A stronger MAPPO-family credit baseline (lit-review "stronger than COMA"). Cite as an alternative not run. | https://jmlr.org/papers/v25/23-0488.html |

## Classic credit assignment and shaping

| key | summary | relevance | verified at |
|---|---|---|---|
| foerster2018coma | COMA: a centralised Q critic with a per-agent counterfactual baseline that marginalises that agent's action under its policy. AAAI 2018, vol. 32(1). | Basis of B7 (COMA-style baseline: λ-return minus the policy-weighted Q, D-006). G2 is the analytic analogue: it marginalises the scan itself (q without drone i) rather than the action under a learned Q. | https://doi.org/10.1609/aaai.v32i1.11794 |
| wolpert2001difference | Derives agent payoff functions (incl. the "wonderful life" / difference utility: world utility minus world utility with the agent removed) that align with the world utility and outperform team games. Adv. Complex Syst. 4(2–3):265–279, 2001. | **Origin of difference rewards.** G2's D_i = q_t − q_t^{−i} is this difference utility, computed exactly from the posterior. | https://doi.org/10.1142/S0219525901000188 |
| agogino2008difference | Analyses and visualises difference, global and local rewards (factoredness vs learnability) in the multi-rover domain, under static and dynamic conditions. JAAMAS 17(2):320–338, 2008. | Canonical multi-rover difference-reward evidence. It motivates G2's team + individual mix (w_T, w_I). | https://doi.org/10.1007/s10458-008-9046-9 |
| ng1999shaping | Potential-based shaping F = γΦ(s′) − Φ(s) leaves the optimal policy unchanged, and it is the only form that does so without knowledge of the dynamics. ICML 1999, pp. 278–287. | Basis of B6 (Φ = −H(b*)). Contrast: G1 is not shaping. It is an unbiased expected reward. | https://mlanthology.org/icml/1999/ng1999icml-policy/ |

## 2022+ multi-agent credit assignment (task a)

| key | summary | relevance | verified at |
|---|---|---|---|
| wang2022shaq | SHAQ: the Markov Shapley value and a Shapley-Bellman operator for value factorisation in Q-learning. NeurIPS 2022, vol. 35, pp. 5941–5954. | Shapley credit with learned Q. G2 uses an exact marginal contribution and no learned Q. With 3 drones, exact Shapley over q needs only 8 coalitions (possible ablation). | https://proceedings.neurips.cc/paper_files/paper/2022/hash/27985d21f0b751b933d675930aa25022-Abstract.html |
| cora2025 | Credit assignment for multi-agent policy gradients through the cooperative-game core: coalition-level marginal advantages, a regularised least-ε-core allocation, and random coalition sampling. arXiv 2506.04265 (v3, Mar 2026). v1 was titled "CORA: Coalitional Rational Advantage Decomposition...". No peer-reviewed venue found. | The strongest modern coalition-marginal alternative to COMA for PG/MAPPO. Like G2 it uses marginals, but it learns them. | https://arxiv.org/abs/2506.04265 |
| kim2026gpae | GPAE: a per-agent value-iteration operator that gives per-agent advantages (no Q), with double-truncated importance sampling for off-policy reuse. It proves contraction and policy invariance. AAMAS 2026, pp. 2895–2903, DOI 10.65109/OBIA4073. | **Lit-review item verified.** It argues that MAPPO's shared GAE advantage gives poor credit, which is the same motivation as G2. GPAE learns per-agent values. G2 instead changes the reward with an exact posterior difference. | https://arxiv.org/abs/2603.02654 ; https://ifaamas.org/Proceedings/aamas2026/pdfs/OBIA4073.pdf (page headers 2895–2903, DOI in footer) |
| sinha2025stacca | STACCA (Shared Transformer Actor-Critic with Counterfactual Advantage): graph-transformer MAPPO with a counterfactual advantage estimator that works with a state-value critic, for networked control. arXiv 2511.13103 (v2 title "Transformer-Based Multi-Agent RL for Networked Systems with Long-Range Interactions"). | **Lit-review item verified.** It notes that COMA-style baselines do not fit MAPPO's V-critic, which is relevant to how B7 is built (its own Q head). Its counterfactual uses learned V values; G2's is exact. | https://arxiv.org/abs/2511.13103 (abstract names STACCA) |
| li2022dae | DAE: analyses the credit assignment and policy bias that reward shaping induces in MAPG, and proposes a GAE-like exponentially weighted difference-advantage estimator. ICML 2022, PMLR 162:13066–13085. | Closest "difference rewards inside an advantage estimator for MAPG" paper, and a warning on shaping bias (relevant to w_I > 0 in G2 and to G6 annealing). | https://proceedings.mlr.press/v162/li22w.html |
| castellini2022drreinforce | Dr.Reinforce: decentralised policy gradients trained on difference rewards. It uses the known reward function, or a learned reward network (Dr.ReinforceR) when the reward is unknown. Neural Comput. Appl. 37(19):13163–13186, published online Nov 2022 (issue dated 2025). | **The direct precedent for G2**: difference rewards inside policy gradients, with the counterfactual computed from the reward function rather than a Q critic. G2 does the same with an exact belief-expected reward. | https://doi.org/10.1007/s00521-022-07960-5 ; https://arxiv.org/abs/2012.11258 |
| wang2022irat | IRAT: each agent learns two policies, one from its dense individual reward and one from the sparse team reward, and uses the individual policy to help the team policy. ICML 2022, PMLR 162:23417–23432. | Team + individual reward mixing in MAPPO, relevant to r_i = w_T r̃ + w_I D_i and G4. | https://proceedings.mlr.press/v162/wang22ao.html |
| kapoor2024prd | PRD-MAPPO: a learned attention mechanism estimates which teammates are relevant to each agent's update, and the team is split dynamically into smaller subgroups for credit. RLC 2024 (arXiv 2408.04295). | Credit assignment in MAPPO via relevance sets. It is an alternative to per-drone difference credit. | https://arxiv.org/abs/2408.04295 |
| mahjoub2023agentimportance | "Agent importance": a cheap difference-style per-agent contribution that correlates strongly with Shapley values in cooperative MARL. AAAI 2023 XAI4DRL workshop. | Supports using a difference (leave-one-out) contribution as a proxy for Shapley. It could serve to analyse G2's D_i. | https://arxiv.org/abs/2312.08466 |
| li2026csca | Counterfactual Shapley Value (φ-value): a causal framework that redistributes rewards to separate skill from luck for temporal credit assignment while preserving the optimal policy. arXiv 2607.16999 (authors list RLJ/RLC 2026). | Recent counterfactual and Shapley credit with a policy-preservation claim. It is mainly temporal and single-agent framed, so cite it only as related. | https://arxiv.org/abs/2607.16999 |

## Variance reduction, state-dependent discounts and stopping (task b)

| key | summary | relevance | verified at |
|---|---|---|---|
| tennenholtz2022terminator | TerMDP: an external observer may terminate episodes. Termination probability enters the dynamics, and learning uses a state-dependent discount 1 − p. NeurIPS 2022, vol. 35, pp. 35696–35709. | **Closest precedent for G1's discount γ(1 − q_t).** In G1 the termination is detection and its probability is computed exactly from the posterior, not learned. | https://proceedings.neurips.cc/paper_files/paper/2022/hash/e83b86156555ab9692743f9f8f67adf1-Abstract.html ; https://arxiv.org/abs/2205.15376 |
| che2023discount | Shows that on-policy PG ignores the discount in the state distribution and proposes a correction that averages powers of γ over trajectory steps. ICML 2023, PMLR 202:4218–4240. | G1's survival weighting s_t corrects the state distribution for detection-termination that rollouts no longer enforce. Che et al. treat the analogous γ^t mismatch. | https://proceedings.mlr.press/v202/che23a.html |
| riberaborrell2025random | Derives policy-gradient formulas for random, policy-dependent stopping times (stochastic and deterministic policies). ICML 2025, PMLR 267:5101–5123. | Theory for policy-dependent termination. Detection time in G1 is exactly such a stopping time. | https://proceedings.mlr.press/v267/borrell25a.html |
| jafferjee2022perla | PERLA: CT-DE critics learn from a single joint-action sample, which gives high-variance gradients. PERLA samples the joint policy inside the critic so that TD updates approximate the expected value under the current joint policy. arXiv 2209.01054. | A variance-reduction route through the critic. G1 reduces variance through the reward (Rao-Blackwellization). | https://arxiv.org/abs/2209.01054 |
| casella1996rao | Rao-Blackwellises accept-reject and Metropolis-Hastings estimators by integrating out the auxiliary uniforms: unbiased, with lower variance. Biometrika 83(1):81–94. | The statistical principle behind G1: replace the sampled detection with its conditional expectation q_t under the belief. (Crossref lists only Casella; JSTOR and later citing work give Casella & Robert.) | https://doi.org/10.1093/biomet/83.1.81 |

## Reward shaping (task c)

| key | summary | relevance | verified at |
|---|---|---|---|
| forbes2025adops | ADOPS: turns arbitrary (intrinsic) shaping rewards into an optimality-preserving form that may depend on the action, which goes beyond potential-based shaping. ICML 2025, PMLR 267:17437–17451. | Modern optimality-preserving shaping. It contrasts with B6's untuned potential shaping and is an option for G6. | https://proceedings.mlr.press/v267/forbes25a.html |
| kapoor2025tar2 | TAR²: redistributes sparse team rewards across time and agents. It is equivalent to potential-based shaping, so optimal policies are preserved. arXiv 2502.04864. | Reward shaping and redistribution in MARL with an invariance guarantee. It relates to B6 and to G2's per-agent split. | https://arxiv.org/abs/2502.04864 |

## POMDP, search, planning and estimation foundations

| key | summary | relevance | verified at |
|---|---|---|---|
| kaelbling1998pomdp | POMDP planning via belief states. Artif. Intell. 101(1–2):99–134, 1998. | Belief-state formulation. Expected reward under the belief is standard here. | https://doi.org/10.1016/S0004-3702(98)00023-X |
| oliehoek2016decpomdp | A short monograph on Dec-POMDPs. SpringerBriefs in Intelligent Systems, 2016. | The problem formulation (sec:problem). | https://doi.org/10.1007/978-3-319-28929-8 |
| stone1975search | Classical search theory (detection functions, optimal effort allocation). Academic Press, Math. in Sci. & Eng. vol. 118, 1975. Lanchester Prize. | Origin of the probability-of-detection framing used by q_t. | https://shop.elsevier.com/books/theory-of-optimal-search/stone/978-0-12-672450-9 (plus library catalogues) |
| deboer2005cem | Tutorial on the cross-entropy method for rare events and optimisation. Ann. Oper. Res. 134(1):19–67, 2005. | Basis of the B3 CEM planners. | https://doi.org/10.1007/s10479-005-5724-z |
| thrun2005probabilistic | Textbook on Bayes filters and particle filters. MIT Press, 2005, ISBN 978-0-262-20162-9. | The particle-filter belief (2048 particles). | https://libcat.library.tamu.edu/Record/in00002091694/Description |

## Left out (not verified)

- **PBIM** (Forbes et al., "Potential-based intrinsic motivation...", 2024): seen only in the ADOPS reference list, and the arXiv record was not found. Not included. Cite ADOPS instead.
- Kapoor et al. 2024, "Agent-Temporal Credit Assignment for Optimal Policy Preservation in Sparse MARL" (arXiv 2412.14779) was verified on arXiv but left out: it overlaps TAR².

## Count

- 32 entries in total, all verified.
- **2022 or later: 19.** These are yu2022mappo, huang2022ppo37, zhong2024harl, wang2022shaq, cora2025, kim2026gpae, sinha2025stacca, li2022dae, castellini2022drreinforce, wang2022irat, kapoor2024prd, mahjoub2023agentimportance, li2026csca, tennenholtz2022terminator, che2023discount, riberaborrell2025random, jafferjee2022perla, forbes2025adops and kapoor2025tar2.
