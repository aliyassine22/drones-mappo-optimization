# MARL for multi-UAV / multi-robot target search under a probabilistic belief (2021-2026): scalability and closeness to our setting

Our setting: 3 drones, one drifting target, 50 s; per-drone particle-filter belief fused from own scans plus scan records over a lossy radio (burst and scattered loss); shared CNN actor with drone-ID one-hot on a 14x14 local belief grid; centralised CNN critic (MAPPO); reward = exact expected detection probability from the global posterior with a survival discount (a Rao-Blackwellised replacement for the sparse +1 detection reward).

Verification legend: "VERIFIED (page opened)" = I opened the URL with a fetch tool and read the content (abstract page, full text or poster page, as noted). "SNIPPET ONLY" = seen only in search-engine results; the fetch failed (MDPI returns HTTP 403 to automated fetch) or was not tried. Treat SNIPPET ONLY entries as UNVERIFIED for any detail beyond title and venue.

## Paper table (per-paper record)

| # | Authors | Title | Venue, year | URL opened | Algorithm | Belief | Target | Comms | Reward | Team/map-size scaling tested | Closeness |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Liao G., Wang J., Yang D., et al. | Multi-UAV Escape Target Search: A Multi-Agent Reinforcement Learning Method | Sensors 24(21):6859, 2024, DOI 10.3390/s24216859 | VERIFIED (full text) https://pmc.ncbi.nlm.nih.gov/articles/PMC11548590/ | ETS-MAPPO (MAPPO + ConvLSTM/noisy-net "STEE" exploration + GCLA mechanism) | Grid Target Existence Probability Map (TEPM), Bayesian cell update, init 0.5; entropy as uncertainty | Moving only when triggered: targets stay still, then "escape" (random step with prob Pc) once a UAV enters detection range | Unrestricted: a shared TEPM plus all UAV positions | Weighted sum: target discovery/re-discovery + uncertainty (entropy) reduction + collision penalty | No. 3 UAVs fixed; only horizon (50-100 steps) and number of targets (5/10/15) varied; more UAVs left to future work | MEDIUM-HIGH: MAPPO, 3 UAVs, probability map, moving target. But perfect comms, an entropy/discovery reward rather than expected detection, and no scaling |
| 2 | Ewers J.-H., Anderson D., Thomson D. | Deep reinforcement learning for time-critical wilderness search and rescue using drones | Frontiers in Robotics and AI 11:1527095, 2025 (arXiv 2405.12800, 2024), DOI 10.3389/frobt.2024.1527095 | VERIFIED (abstract https://arxiv.org/abs/2405.12800 and full text https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1527095/full) | SAC (single agent), continuous actions via cubature | A priori probability distribution map (PDM) | Static (fixed PDM) | None (single drone) | New probability mass covered by the path, normalised by the total; penalties for out-of-bounds and revisits | Random PDMs in training; no team- or map-size transfer test reported | MEDIUM on the reward (a probability-mass reward is the nearest relative of ours), LOW otherwise: single agent, static target, no comms |
| 3 | Yehoshua R., Heredia-Juesas J., Wu Y., et al. (incl. Amato C.) | Decentralized Reinforcement Learning for Multi-Target Search and Detection by a Team of Drones | arXiv 2103.09520, 2021 | VERIFIED (abstract only) https://arxiv.org/abs/2103.09520 | Fully decentralised MADRL (algorithm not named in the abstract) | Not stated in the abstract | Static, multiple targets | Not stated | Not stated | Not stated in the abstract | LOW-MEDIUM: decentralised drone-team search, static targets; details unverified beyond the abstract |
| 4 | Igoe C., Ghods R., Schneider J. | Multi-Agent Active Search: A Reinforcement Learning Approach | IEEE RA-L, 2022 (online 2021), DOI 10.1109/LRA.2021.3131697 | SNIPPET ONLY (bibliographic listing https://www.bohrium.com/paper-details/multi-agent-active-search-a-reinforcement-learning-approach/813184925749477377-2536, seen in search results, not opened) | RL in the belief space of the POMDP | Poisson point process belief | Static (active search) | Not verified | Not verified | Snippets say the policies adapt to the number of available agents; not verified | MEDIUM (unverified): a belief-space MARL search with a claimed agent-count adaptation |
| 5 | Tabib W., Stecklein J., McDowell C., et al. (CMU, Schneider J.) | Decentralized Uncertainty-Aware Active Search with a Team of Aerial Robots | arXiv 2410.08507, 2024 | VERIFIED (full HTML) https://arxiv.org/html/2410.08507v1 | GUTS: Thompson sampling, no learning component (the intro's "MARL" wording is not borne out by the method) | 2D grid, Bayesian linear model, Gaussian posterior via EM | Static (apriltags, objects on the ground) | Real mesh radios; robots share poses, goals and detections "when available"; designed to be robust to dropouts, but tested only as comms on vs off (no loss model) | Posterior-sample distance to the most-confident set plus a detection indicator term | 2-3 robots in simulation, 2 in hardware; three areas (15,000-72,100 m^2), but not a systematic scaling study | MEDIUM on comms realism and decentralised belief, LOW on method (not RL, static targets) |
| 6 | Verma A., Gupta T., Schneider J. | QUEST: Q-Learning for Uncertainty-Guided Efficient Search Teams | NeurIPS 2026 (poster) | VERIFIED (poster abstract page) https://neurips.cc/virtual/2026/poster/148917 | Graph-attention Q-networks, decentralised and asynchronous | Shared belief over the environment plus budget and teammate routes "if available" | Appears static ("locating all objects"); not stated | Robust to unseen communication outages | Not specified on the page (Bellman objective; F-score reported) | YES for team size and composition: one policy for single robots, homogeneous teams and UAV-UGV teams; transfers to unseen compositions; gains grow with team size (4 robots: F-score 0.910 vs 0.875). Map size not reported | MEDIUM-HIGH on scalability and comms robustness. Lacks a moving target and an expected-detection reward (static objects, F-score) |
| 7 | (authors not captured) | Reinforcement-Learning-Based Multi-UAV Cooperative Search for Moving Targets in 3D Scenarios | MDPI Drones 8(8):378, 2024, DOI 10.3390/drones8080378 | SNIPPET ONLY (fetch of https://www.mdpi.com/2504-446X/8/8/378 returned 403) | AM-MAPPO (per snippets) | Regional uncertainty map (per snippets) | Moving | Not verified | Uncertainty reduction plus captured targets (per snippets) | A field-of-view encoding handles changing input dimensions (snippet); scaling test not verified | MEDIUM (unverified): MAPPO, moving targets |
| 8 | (authors not captured) | Efficient Exploration-Enabled Multi-Agent Reinforcement Learning for Multi-UAV Cooperative Target Search | MDPI Drones 10(9):665 (2025/2026) | SNIPPET ONLY (fetch returned 403) | AEQMIX (QMIX variant), per snippets | Distributed belief-memory fusion, per snippets | Not verified | Connectivity-aware UAV-to-UAV comms, per snippets | Search rate and coverage, per snippets | Calls itself "scalable"; not verified | MEDIUM (unverified): belief fusion under connectivity limits |
| 9 | (authors not captured) | Multiple UAV Reconnaissance and Search with Limited Communication Range Using Semantic Episodic Memory in RL | MDPI Drones 8(8):393, 2024, DOI 10.3390/drones8080393 | SNIPPET ONLY | MARL in a Dec-POMDP | Per-UAV belief maps fused with a max-plus-sum rule | Static (unknown targets) | Range-limited | Not verified | Not verified | MEDIUM (unverified): per-agent belief fusion under range-limited comms |
| 10 | (authors not captured) | AoI- and DS-Enhanced Cooperative Search for Multi-UAV Systems Under Spatially Structured Communication Constraints | MDPI Electronics 15(9):1875 | SNIPPET ONLY | Not verified (RL status unclear) | Evidential (Dempster-Shafer) belief fusion weighted by age of information | Not verified | Delayed belief uploads and blocked signals | Not verified | Not verified | MEDIUM (unverified) on comms realism: stale or delayed belief |
| 11 | (authors not captured) | USVs Path Planning for Maritime Search and Rescue Based on POS-DQN: Probability of Success-Deep Q-Network | MDPI JMSE 12(7):1158, 2024, DOI 10.3390/jmse12071158 | SNIPPET ONLY | DQN with a probability-of-success reward (USVs, not UAVs) | SAR probability map (presumably) | Not verified (maritime drift likely; unverified) | Not verified | Probability of success (POS), per its title | Not verified | MEDIUM on the reward idea (POS is close to expected detection); a different domain |
| 12 | Lee C., Cho G. | ERPPO: Entropy Regularization-based Proximal Policy Optimization | arXiv 2605.13131, 2026 | VERIFIED (abstract) https://arxiv.org/abs/2605.13131 | PPO variant, compared with MAPPO | "Distributional spatiotemporal ambiguity" learner | Not stated | Not stated | Not stated | Not stated | LOW |
| 13 | (authors not captured) | Graph-based multi-agent reinforcement learning for collaborative search and tracking of multiple UAVs | Chinese Journal of Aeronautics 38:103214, 2025 | SNIPPET ONLY (https://ui.adsabs.harvard.edu/abs/2025ChJAn..3803214Z/abstract) | Graph attention MARL | Spatial graph (no probability map reported) | Tracking (moving) | Not verified | Not verified | Snippet: "can be extended to applications with a larger number of agents" | MEDIUM (unverified) on scalability; no belief map |

Requested items NOT FOUND: "BSR-MAPPO" (2026) and "SAREnv" (2025) gave no hits in a targeted search; treat both as UNVERIFIED or nonexistent under those names. A multi-agent Ewers paper was not found: both Ewers papers I could find are single-agent (a 2026 J. Intell. Robot. Syst. follow-up on recurrent autoencoders was seen only as a snippet). Manjanna 2018 is outside the 2021-2026 window and was not checked.

## Which MARL search papers use probability-of-detection or belief-mass rewards?

### Takeaway
Rewards on probability mass or probability of success exist, but mostly in single-agent or non-UAV work (Ewers et al., SAC, single drone; POS-DQN, USVs). The multi-UAV MARL papers I verified (ETS-MAPPO) use mixed discovery, entropy-reduction and collision rewards. I found no verified MARL paper whose reward is the exact expected detection probability from a posterior with a survival discount.

### Cited Findings
- Ewers et al.'s reward is the new probability mass covered by the buffered flight path, normalised by the total available probability, with penalties for out-of-bounds moves and revisits; it uses SAC on a single drone over a fixed a-priori PDM — [Frontiers 2025](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1527095/full)
- Ewers et al. report beating coverage and search-planning baselines by over 160% in search time — [arXiv 2405.12800](https://arxiv.org/abs/2405.12800)
- ETS-MAPPO's reward is a weighted sum of a target-search reward (discovery and re-discovery), an environment-search reward from the reduction in cell uncertainty (entropy), and a collision penalty — [Sensors 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11548590/)
- POS-DQN uses a "probability of success" quantity for USV maritime SAR path planning (seen in snippet and title only) — [JMSE 2024](https://www.mdpi.com/2077-1312/12/7/1158)
- QUEST does not specify its reward on the poster page; it reports F-score — [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/148917)
- GUTS (CMU) uses a Thompson-sampling loss (posterior-sample distance plus a detection indicator), not an RL reward — [arXiv 2410.08507](https://arxiv.org/html/2410.08507v1)

### Inferences
- Our exact expected-detection reward with a survival discount, computed from the global posterior (a Rao-Blackwellised version of the sparse +1), appears new in MARL search. Its nearest relatives are Ewers' covered-probability-mass reward (single agent, static prior, heuristic coverage of mass rather than a sensor-model detection probability) and POS-style rewards in classical search theory and in POS-DQN.
- The common MARL alternative is entropy or uncertainty reduction (ETS-MAPPO, AM-MAPPO). It rewards information, not detection, and can favour scanning low-probability cells.

### Gaps
- BSR-MAPPO (2026) and SAREnv (2025) could not be found; they may not exist under those names.
- POS-DQN's exact reward formula, its belief model and whether its target drifts were not verified (MDPI blocks fetching).
- No multi-agent Ewers paper was found.

## Which MARL search papers test generalisation to different team sizes or bigger areas, and with what architecture?

### Takeaway
Team-size generalisation in learned search is shown mainly with graph-attention or GNN policies (QUEST, NeurIPS 2026; graph-based MARL in the Chinese Journal of Aeronautics 2025, unverified). Probability-map MAPPO papers (ETS-MAPPO) fix the team at 3 and leave scaling to future work. I found no verified search paper that tests a belief-grid policy on a larger map than it was trained on.

### Cited Findings
- QUEST: one graph-attention Q-network policy covers single robots, homogeneous teams and UAV-UGV teams, transfers to team compositions unseen in training (10% less travel, 12% less redundant coverage), and its advantage grows with team size (4 robots: F-score 0.910 vs 0.875) — [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/148917)
- ETS-MAPPO: 3 UAVs throughout; only the horizon (50-100 steps) and the number of targets (5/10/15) vary; larger UAV teams are named as future work — [Sensors 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11548590/)
- GUTS: 2-3 robots in simulation and three flight areas of 15,000-72,100 m^2, but no systematic scaling study — [arXiv 2410.08507](https://arxiv.org/html/2410.08507v1)
- A graph-attention MARL for search and tracking reports that it "can be extended to applications with a larger number of agents" (snippet only) — [CJA 2025 (ADS)](https://ui.adsabs.harvard.edu/abs/2025ChJAn..3803214Z/abstract)
- Related exploration work (not target search) scales with multi-head attention (training capped at 16 robots) — [arXiv 1911.01774](https://arxiv.org/pdf/1911.01774) (search snippet; not opened)

### Inferences
- Our egocentric 14x14 local-belief CNN actor is input-size-invariant in map size by construction. With a drone-ID one-hot it is NOT team-size-agnostic unless the ID is padded or removed. That is a design point to state explicitly when claiming scalability.
- The usual routes to team-size invariance in this literature are attention or GNN over teammates (QUEST, CJA 2025) and egocentric local maps. Mean pooling was not seen in the verified search papers.

### Gaps
- Map-size transfer for belief-grid MARL search: I found no verified example.
- The scaling claims of AM-MAPPO (Drones 2024) and AEQMIX (Drones 2026) are unverified (403 errors).

## Which handle moving targets and lossy or limited communication?

### Takeaway
Moving or evading targets appear in MAPPO-based UAV search (ETS-MAPPO with triggered escape; AM-MAPPO moving targets, unverified), usually with perfect or shared-map communication. Communication imperfections appear as range limits (Drones 8:393), delay or blockage (Electronics 15:1875), connectivity awareness (AEQMIX), or comms on/off and outages (GUTS, QUEST). None of these was verified to model burst plus scattered packet loss of scan records.

### Cited Findings
- ETS-MAPPO targets switch to escaping when a UAV enters their detection range (a random step with probability Pc for a time window, then stationary); comms are unrestricted (a shared TEPM and all positions) — [Sensors 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11548590/)
- GUTS shares poses, goals and detections over mesh radios "when available" and is evaluated only as comms on vs off — [arXiv 2410.08507](https://arxiv.org/html/2410.08507v1)
- QUEST stays robust under communication outages and robot failures not seen in training — [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/148917)
- Per-UAV belief maps fused by max-plus-sum under limited communication range, static targets (snippet only) — [Drones 2024, 8:393](https://doi.org/10.3390/drones8080393)
- Age-of-information-weighted evidential fusion for delayed or blocked belief uploads (snippet only) — [Electronics 15:1875](https://www.mdpi.com/2079-9292/15/9/1875)
- AEQMIX: connectivity-aware UAV-to-UAV comms with distributed belief-memory fusion (snippet only) — [Drones 10:665](https://www.mdpi.com/2504-446X/10/9/665)
- AM-MAPPO: multi-UAV search for moving targets in 3D, reducing regional uncertainty (snippet only) — [Drones 2024, 8:378](https://doi.org/10.3390/drones8080378)

### Inferences
- Our combination of a continuously drifting target, a per-drone particle filter and scan-record exchange under burst and scattered loss is more realistic on both axes than the verified works. ETS-MAPPO's target moves only when triggered, and its map is shared perfectly.

### Gaps
- No verified paper models Gilbert-Elliott-style burst packet loss in MARL search; the search found none.
- The comms models in the Drones and Electronics papers are unverified beyond snippets.

## Is there any paper that does all of: scalable shared actor + belief-based moving-target search + lossy comms + expected-detection reward? If none, what are the 3 nearest and what does each lack?

### Takeaway
No. Across the searches (about 18 tool calls), no 2021-2026 paper combined all four. The three nearest verified works are ETS-MAPPO (Liao et al., Sensors 2024), QUEST (Verma, Gupta, Schneider, NeurIPS 2026) and Ewers et al. (Frontiers in Robotics and AI 2025). Each covers a different subset.

### Cited Findings
- Nearest 1, ETS-MAPPO: MAPPO, 3 UAVs, a Bayesian target-probability grid, escaping targets. Lacks: lossy or limited comms (shared map), an expected-detection reward (it uses discovery plus entropy), team- or map-size scaling, and a continuously moving target — [Sensors 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11548590/)
- Nearest 2, QUEST: a decentralised graph-attention policy that generalises across team size and composition and is robust to comms outages. Lacks: a moving target (static objects), a particle-filter or drifting-target belief, an expected-detection reward (F-score; reward unspecified), MAPPO or actor-critic, and a packet-loss model (outages only) — [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/148917)
- Nearest 3, Ewers et al.: a probability-mass reward over a PDM (closest to our reward). Lacks: multiple agents, comms, a moving target and scaling tests — [Frontiers 2025](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1527095/full)
- Honourable mention, GUTS (CMU): decentralised aerial teams with real radios and dropout robustness, but not RL, static targets, and a Thompson-sampling loss — [arXiv 2410.08507](https://arxiv.org/html/2410.08507v1)

### Inferences
- Defensible novelty claim: to our knowledge (based on this search), no MARL search work combines (a) an exact expected-detection reward with a survival discount computed from a posterior, (b) per-agent particle-filter beliefs fused from scan records over burst and scattered lossy links, (c) a continuously drifting target, and (d) a shared egocentric-belief actor. Phrase it as "to our knowledge" because the MDPI papers could not be read in full.
- For scalability, the field's standard is attention or GNN (QUEST). Our egocentric CNN gives map-size invariance, but the drone-ID one-hot ties the actor to N=3 unless it is handled. Testing N in {2, 4, 5} and larger maps would separate our work from ETS-MAPPO, which did neither.

### Gaps
- The MDPI papers (Drones 8:378, 8:393, 10:665; Electronics 15:1875; JMSE 12:1158) could not be fetched (HTTP 403). Any of them could partly overlap (for example AEQMIX's belief fusion under connectivity limits) and should be checked by hand before a novelty claim is finalised.
- The full text of Igoe et al. (RA-L 2022) was not opened; its agent-count adaptation claim is unverified.
- IEEE Xplore (T-AES, TVT, RA-L) was not searched directly; papers there may be missed.
