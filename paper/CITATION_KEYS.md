# Citation keys (agreed before writing)

**Format: IEEE (IEEEtran, numeric \cite{}).** **User requirement: at least 10 references from 2022 or later.** Classic foundations (PPO, GAE, COMA, difference rewards, POMDP) are kept because the method builds on them directly. The research agents must find and verify enough 2022+ work (multi-UAV search MARL, MAPPO variants, credit assignment, lossy-communication MARL, belief-based search) to exceed 10.

Writers cite with these keys. The research agents fill `paper/refs.bib` with **verified** entries for them. If an entry cannot be verified, its bib entry gets `note = {UNVERIFIED}` and the research notes say so. Research agents may add further keys and list them at the bottom of this file.

| key | work |
|---|---|
| schulman2017ppo | Schulman et al., Proximal Policy Optimization Algorithms, 2017 |
| schulman2016gae | Schulman et al., High-Dimensional Continuous Control Using Generalized Advantage Estimation, ICLR 2016 |
| yu2022mappo | Yu et al., The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games, NeurIPS 2022 |
| dewitt2020ippo | de Witt et al., Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge?, 2020 |
| foerster2018coma | Foerster et al., Counterfactual Multi-Agent Policy Gradients, AAAI 2018 |
| ng1999shaping | Ng, Harada, Russell, Policy invariance under reward transformations, ICML 1999 |
| wolpert2002difference | Wolpert & Tumer, Optimal payoff functions for members of collectives (difference utility) |
| agogino2008difference | Agogino & Tumer, multi-rover difference rewards (AAMAS / JAAMAS) |
| tennenholtz2022terminator | Tennenholtz et al., Reinforcement Learning with a Terminator, NeurIPS 2022 |
| ewers2025sar | Ewers, Anderson, Thomson, DRL for time-critical wilderness SAR with drones, Frontiers in Robotics and AI 2025 (arXiv 2405.12800) |
| bsrmappo2026 | BSR-MAPPO, belief-aware graph-token MAPPO for multi-UAV search, 2026 |
| etsmappo2024 | ETS-MAPPO, multi-UAV target search, 2024 |
| sarenv2025 | SAREnv benchmark, Drones 2025 |
| mute2026 | MUTE, counterfactual message value, 2026 |
| dgmappo2026 | DG-MAPPO, 2026 |
| cora2025 | CORA, core-based credit assignment, 2025 |
| wang2022shaq | SHAQ, Shapley Q-value, NeurIPS 2022 |
| kaelbling1998pomdp | Kaelbling, Littman, Cassandra, Planning and acting in partially observable stochastic domains, AIJ 1998 |
| oliehoek2016decpomdp | Oliehoek & Amato, A Concise Introduction to Decentralized POMDPs, 2016 |
| stone1975search | Stone, Theory of Optimal Search, 1975 (or Koopman's search theory) |
| deboer2005cem | de Boer et al., A Tutorial on the Cross-Entropy Method, 2005 |
| thrun2005probabilistic | Thrun, Burgard, Fox, Probabilistic Robotics, 2005 |
| huang2022ppo37 | Huang et al., The 37 Implementation Details of PPO, ICLR blog track 2022 |
| casella1996rao | Casella & Robert, Rao-Blackwellisation of sampling schemes, Biometrika 1996 |

## Added by research agents

### From the theory/credit-assignment research agent (bib: research/refs_theory.bib, notes: research/notes_theory.md)
**Rename:** use `wolpert2001difference` instead of `wolpert2002difference` (the canonical paper is Wolpert & Tumer, Advances in Complex Systems, 2001).

| key | work |
|---|---|
| wolpert2001difference | Wolpert & Tumer, Optimal payoff functions for members of collectives, Adv. Complex Syst. 2001 (replaces wolpert2002difference) |
| zhong2024harl | Zhong et al., Heterogeneous-Agent Reinforcement Learning (HAPPO/HATRPO), JMLR 2024 |
| kim2026gpae | Kim et al., Generalized Per-Agent Advantage Estimation (GPAE), AAMAS 2026 |
| sinha2025stacca | Sinha, Ustaomeroglu, Qu, Transformer-based MARL for networked systems (STACCA), arXiv 2025 |
| li2022dae | Li, Xie, Lu, Difference Advantage Estimation for MAPG, ICML 2022 |
| castellini2022drreinforce | Castellini et al., Difference Rewards Policy Gradients (Dr.Reinforce), Neural Comput. Appl. (online 2022) |
| wang2022irat | Wang et al., Individual Reward Assisted MARL (IRAT), ICML 2022 |
| kapoor2024prd | Kapoor et al., Partial Reward Decoupling in MAPPO (PRD-MAPPO), RLC 2024 |
| mahjoub2023agentimportance | Mahjoub et al., Efficiently Quantifying Individual Agent Importance in Cooperative MARL, 2023 |
| li2026csca | Li, Lee, Bareinboim, Counterfactual Shapley Credit Assignment, 2026 |
| che2023discount | Che, Vasan, Mahmood, Correcting discount-factor mismatch in on-policy PG, ICML 2023 |
| riberaborrell2025random | Ribera Borrell, Richter, Schütte, RL with Random Time Horizons, ICML 2025 |
| jafferjee2022perla | Jafferjee et al., Taming MARL with Estimator Variance Reduction (PERLA), 2022 |
| forbes2025adops | Forbes et al., Action-Dependent Optimality-Preserving Reward Shaping (ADOPS), ICML 2025 |
| kapoor2025tar2 | Kapoor et al., Redistributing Rewards Across Time and Agents for MARL (TAR²), 2025 |

### Domain research agent (file: research/refs_domain.bib; notes: research/notes_domain.md)
Keys above verified and kept unchanged: ewers2025sar, bsrmappo2026 (repo only, publication UNVERIFIED), etsmappo2024, sarenv2025, mute2026 (arXiv 2607.03473), dgmappo2026 (arXiv 2601.17069).

| key | work |
|---|---|
| manjanna2018adaptive | Manjanna, van Hoof, Dudek, RL with Non-uniform State Representations for Adaptive Search, IEEE SSRR 2018 (key G1 prior: probability-mass proxy reward, unbiasedness) |
| peake2020wisar | Peake et al., Wilderness Search and Rescue Missions using Deep RL, IEEE SSRR 2020 |
| ewers2025rae | Ewers, Anderson, Thomson, Recurrent Auto-Encoders for Enhanced DRL in Wilderness SAR Planning, arXiv 2502.19356, 2025 |
| liu2024ammappo | Liu et al., RL-Based Multi-UAV Cooperative Search for Moving Targets in 3D Scenarios, Drones 2024 |
| hong2025mprs | Hong et al., Multi-UAV Dynamic Target Search Based on Multi-Potential-Field Fusion Reward Shaping MAPPO, Drones 2025 |
| wang2025interference | Wang et al., Collaborative Search Algorithm for Multi-UAVs Under Interference Conditions (MARL), Drones 2025 |
| chen2026aeqmix | Chen et al., Efficient Exploration-Enabled MARL for Multi-UAV Cooperative Target Search (AEQMIX), Drones 2026 |
| shen2023dnqmix | Shen et al., Multi-UAV Cooperative Search Based on RL With a Digital Twin Driven Training Framework, IEEE TVT 2023 |
| su2023searchtrack | Su & Qian, Multi-UAV Cooperative Searching and Tracking for Moving Targets Based on MARL, Applied Sciences 2023 |
| liu2024posdqn | Liu, Shan, Xu, USVs Path Planning for Maritime SAR Based on POS-DQN, JMSE 2024 |
| banerjee2024decster | Banerjee & Schneider, Decentralized Multi-Agent Active Search and Tracking when Targets Outnumber Agents, ICRA 2024 |
| wu2023adversarial | Wu et al., Adversarial Search and Tracking with MARL in Sparsely Observable Environment, IEEE MRS 2023 |
| kafadar2026valueaware | Kafadar et al., Value-Aware Prediction for Robust Multi-Agent Coordination Under Communication Loss, arXiv 2607.17914 (IROS 2026) |
| bansal2026agentcomm | Bansal & Gangwani, AgentComm-Bench, arXiv 2603.20285, 2026 |
| yuan2023dacom | Yuan et al., DACOM: Learning Delay-Aware Communication for MARL, AAAI 2023 |
| zhang2026vil2c | Zhang et al., VIL2C: Value-of-Information Aware Low-Latency Communication for MARL, AAAI 2026 |
| hu2024commformer | Hu et al., Learning Multi-Agent Communication from Graph Modeling Perspective (CommFormer), ICLR 2024 |
| yuan2024certification | Yuan et al., Robust Multi-agent Communication via Multi-view Message Certification, Sci. China Inf. Sci. 2024 |
| zhu2024commsurvey | Zhu, Dastani, Wang, A survey of multi-agent deep RL with communication, JAAMAS 2024 |
| wen2022mat | Wen et al., Multi-Agent RL is a Sequence Modeling Problem (MAT), NeurIPS 2022 |
| zhong2024harl | Zhong et al., Heterogeneous-Agent Reinforcement Learning (HARL/HAPPO), JMLR 2024 |
| ellis2023smacv2 | Ellis et al., SMACv2, NeurIPS 2023 |
| bettini2024benchmarl | Bettini, Prorok, Moens, BenchMARL, JMLR 2024 |
| rutherford2024jaxmarl | Rutherford et al., JaxMARL, NeurIPS 2024 Datasets and Benchmarks |
