# GNN policies for multi-robot control, coverage and exploration: transfer to more robots and larger maps

Verification convention: "opened" means I fetched that URL in this session and read it (abstract, HTML full text, or PDF text extracted locally). Anything not opened is marked UNVERIFIED. Where a venue is not printed on the opened page, it is flagged.

## Per-paper records (candidate citations, verified or corrected)

**1. Tolstaya, Gama, Paulos, et al. "Learning Decentralized Controllers for Robot Swarms with Graph Neural Networks."** arXiv:1903.10527 (v1 Mar 2019, v4 Mar 2021). Opened: https://arxiv.org/abs/1903.10527
- Authors confirmed: E. Tolstaya, F. Gama, J. Paulos, G. Pappas, V. Kumar, A. Ribeiro.
- Venue: the arXiv page names no venue. CoRL 2019 (PMLR vol. 100) is widely cited but I did not open the PMLR page, so the venue is UNVERIFIED.
- Learning: imitation learning of a centralized controller that has global information. Not RL.
- Observation/communication: local states only; time-varying, range-limited communication graph; multi-hop aggregation GNN. No lossy links.
- Agent-count transfer: no explicit claim in the abstract. The abstract studies how a smaller communication radius and higher speeds raise the value of multi-hop information. Map-size transfer: not applicable (free-space flocking).
- Domain: flocking.

**2. Khan, Tolstaya, Ribeiro, Kumar. "Graph Policy Gradients for Large Scale Robot Control."** arXiv:1907.03822 (v4 Dec 2019). Opened: https://arxiv.org/abs/1907.03822
- The arXiv page names no venue (CoRL 2019 is often cited; UNVERIFIED).
- Learning: RL, using the authors' policy-gradient algorithm "Graph Policy Gradients (GPG)" with a GCN policy. Not PPO/MAPPO.
- Communication: local GCN aggregation over a robot graph.
- Agent-count transfer: YES. The abstract claims zero-shot transfer from 3 training robots to "over hundred" robots. It gives no metrics.
- Map-size transfer: not shown. Domain: formation flying.

**3. Jiang, Dun, Huang, et al. "Graph Convolutional Reinforcement Learning" (DGN).** arXiv:1810.09202, ICLR 2020 (the comment field reads "ICLR'20"). Opened: https://arxiv.org/abs/1810.09202
- Authors confirmed: J. Jiang, C. Dun, T. Huang, Z. Lu.
- Learning: RL with multi-head-attention "relation kernels" over a dynamic agent graph, plus a temporal relation regularizer. The abstract names no base algorithm (I recall Q-learning, but the opened page does not confirm it).
- Communication: dynamic neighbour graph. Not lossy.
- Agent-count and map-size transfer: no claim in the abstract (gap). Domain: generic cooperative MARL games.

**4. Li, Gama, Ribeiro, Prorok. "Graph Neural Networks for Decentralized Multi-Robot Path Planning."** arXiv:1912.06095, IROS 2020 (stated in the arXiv comments). Opened: https://arxiv.org/abs/1912.06095 and the full PDF https://arxiv.org/pdf/1912.06095 (text extracted).
- Learning: imitation learning of the centralized Conflict-Based Search expert, with an "online expert" (OE) aggregation variant. Not RL.
- Observation: egocentric local field of view, r_FOV = 4 cells, processed by a CNN.
- Communication: range-limited, r_COMM = 5, K-hop GNN. The authors explicitly assume instant, delay-free communication and list time-delayed aggregation as future work.
- Agent-count and map-size transfer: YES, both together. Training used 20×20 grids with 10% obstacles and 10 robots. A model trained on 10 robots was tested on 60 robots in 50×50 maps, with map size scaled to keep robot density constant. The paper reports "no degradation of performance" and "tests scaling to a factor of 6x... without noticeable performance deterioration." Models trained on larger teams (8, 10, 12) generalise better than those trained on 4 robots, whose communication topologies are "idiosyncratic."
- Domain: grid multi-agent path finding (MAPF).

**5. Gosrich, Mayya, Li, et al. "Coverage Control in Multi-Robot Systems via Graph Neural Networks."** ICRA 2022, DOI 10.1109/ICRA46639.2022.9811854; arXiv:2109.15278. Opened: https://arxiv.org/abs/2109.15278 and the PDF https://arxiv.org/pdf/2109.15278 (text extracted). The venue and DOI come from a search result pointing to the IEEE Xplore record (https://unpaywall.org/10.1109%2FICRA46639.2022.9811854); I did not open the Xplore page.
- Author list correction: Walker Gosrich, Siddharth Mayya, Rebecca Li, James Paulos, **Mark Yim**, Alejandro Ribeiro, Vijay Kumar. Mark Yim was missing from the candidate citation.
- Learning: imitation learning with MSE loss against a clairvoyant expert controller. The baseline is limited-range Lloyd's algorithm. Not RL.
- Observation: each robot senses an importance density field within radius r. The field is a Gaussian mixture with m peaks.
- Communication: range-limited inter-robot graph, K-hop GNN (K = 0 to 2). Removing the graph edges at test time "reduces GNN performance severely." No lossy-link modelling.
- Agent-count transfer: YES, but modest. Models trained with N in {5, 10, 20, 30} were tested across the same range. Performance is best at the training N and degrades as N moves further from it, but every model outperformed Lloyd's in every condition. A model trained with N = 10 also ran qualitatively with N = 20.
- Map-size transfer: qualitative only. Training used an 8×40 rectangle; the policy "transfers well to different sized and shaped (even non-convex) environments." Sensor-radius transfer was also tested (r in {1, 2, 3, 4}).
- Domain: coverage control.

**6. Agarwal, Muthukrishnan, Gosrich, et al. "LPAC: Learnable Perception-Action-Communication Loops with Applications to Coverage Control."** IEEE Transactions on Robotics, vol. 41, pp. 5986–6005, 2025, DOI 10.1109/TRO.2025.3619047; arXiv:2401.04855 (Jan 2024). Opened: https://arxiv.org/abs/2401.04855 and HTML https://arxiv.org/html/2401.04855 (first 100k characters read).
- Author list correction: S. Agarwal, R. Muthukrishnan, W. Gosrich, **V. Kumar, A. Ribeiro**. The order is Kumar then Ribeiro.
- Learning: imitation learning (MSE, Adam) from 100k samples of a clairvoyant centralized CVT planner. Not RL.
- Observation: four egocentric 32×32 channels, built by cropping a 256 m × 256 m local map and bilinearly downsampling it:
  - the observed importance map;
  - a boundary map;
  - two neighbour-offset maps (x and y, normalised by communication range).
  The robot's sensor footprint is 64 m × 64 m. The maps go through a 3-layer CNN, then the GNN, then an MLP.
- Importance field: a static, deterministic sum of truncated Gaussians, not a probabilistic belief.
- Communication: radius 128 m, undirected graph, K = 3 hops is best. Asynchronous deployment is deferred to a companion paper (record 10). The text I read models no packet loss or delay; the noise tests perturb position estimates only.
- Agent-count transfer: YES. Trained on 32 robots in a 1024 m map, tested on 8 to 64 robots. With 32 or more robots and features, LPAC is at least 20% better than decentralized CVT. It is 9% worse with only 8 features and poor with very few robots.
- Map-size transfer: YES. Tested from 1024 m up to 2048 m environments with 32 to 128 robots at constant density. Cost relative to the clairvoyant planner is about 2× for LPAC, about 2.5× for centralized CVT and about 2.8× for decentralized CVT.
- Robustness: largely unaffected by position noise up to 15 m std, with some degradation at 20 m. On real traffic-light data from 50 US cities with no retraining, cost is about 1.9× clairvoyant when there are more than 30 features.
- Domain: coverage control.

## Per-paper records (2020–2026 follow-ups)

**7. Tolstaya, Paulos, Kumar, Ribeiro. "Multi-Robot Coverage and Exploration using Spatial Graph Neural Networks."** arXiv:2011.01119 (v3 Jul 2021). Opened: https://arxiv.org/abs/2011.01119
- The arXiv page lists no venue.
- Learning: imitation of an expert open-loop routing solution, per the abstract. A search snippet says RL training is also demonstrated, but that is not confirmed from the opened page.
- Observation: the map is discretised into a spatial graph of locations, with robots as nodes; the design exploits spatial equivariance.
- Transfer: claims generalisation to "much larger maps and larger teams" than the expert can handle; demonstrated with 10 simulated quadrotors among dozens of buildings. A secondary summary (Lacuna) says 4 training robots transferred to 100, but that is UNVERIFIED against the paper.
- Domain: coverage and exploration.

**8. Blumenkamp, Morad, Gielis, et al. "A Framework for Real-World Multi-Robot Systems Running Decentralized GNN-Based Policies."** ICRA 2022 (stated in the arXiv comments); arXiv:2111.01777. Opened: https://arxiv.org/abs/2111.01777
- Authors: J. Blumenkamp, S. Morad, J. Gielis, Q. Li, A. Prorok.
- System: ROS2 with ad-hoc wireless communication and fully decentralized, asynchronous execution of GNN policies.
- Motivation (from the arXiv abstract and search snippets): earlier GNN work assumed centralized, synchronous simulation, whereas real messages "can be lost or delayed." The paper reports first real-world decentralized deployment. The task is a passage scenario requiring tight coordination; the repository name rl_multi_agent_passage suggests RL.
- Not found on the opened page: quantitative delay or loss results, and agent-count scaling.

**9. Chiun, Zhang, Wang, et al. "MARVEL: Multi-Agent Reinforcement Learning for constrained field-of-View multi-robot Exploration in Large-scale environments."** arXiv:2502.20217 (Feb 2025). The page names no venue. Opened: https://arxiv.org/abs/2502.20217 and https://arxiv.org/html/2502.20217
- Authors: J. Chiun, S. Zhang, Y. Wang, Y. Cao, G. Sartoretti.
- Learning: RL with discrete soft actor-critic (SAC) under centralized training with decentralized execution (CTDE). The critic is privileged: it sees ground truth and other agents' actions. Not PPO.
- Observation: graph attention over a graph of sampled viewpoints. Node features are relative position, frontier utility, agent occupancy, a guidepost, and heading.
- Communication: assumes perfect communication and a shared map.
- Agent-count transfer: YES. Trained with 4 agents on 90 m × 90 m maps (5,663 maps); tested with 2, 4 and 8 agents.

  | Agents | MARVEL trajectory length | Best baseline (trajectory length) | Success |
  |---|---|---|---|
  | 2 | 505 | NBVP, 534 | 100% |
  | 4 | 358 | NBVP, 417 | 100% |
  | 8 | 279 | MMPF, 311 | 100% |

- Also transfers to 90° and 180° FoV and to 12 m and 15 m sensor ranges without retraining. No map-size transfer beyond 90 m × 90 m was found.
- Hardware: 4 Crazyflie drones.
- Domain: constrained-FoV exploration.

**10. Agarwal, Vatnsdal, Garcia Camargo, et al. "A Scalable Multi-Robot Framework for Decentralized and Asynchronous Perception-Action-Communication Loops."** arXiv:2309.10164 (v1 2023, v3 Sep 2026); the page names no venue. Opened: https://arxiv.org/abs/2309.10164
- Authors: S. Agarwal, F. Vatnsdal, R. Garcia Camargo, C. Nieto-Granda, V. Kumar, A. Ribeiro.
- System: an asynchronous, buffered multi-rate execution of the LPAC-style GNN.
- Scale: up to 20 real quadrotors outdoors and up to 100 robots in simulation.
- Packet loss: a search snippet says the paper sweeps packet loss from 0 to 100% and that the GNN exploits redundant links at N = 20. The opened abstract does not mention packet loss, so that claim is UNVERIFIED.

**11. Lai, Tsai. "Predictive Lightweight MARL for Resilient Coverage in Sparse-Signaling Aerial Networks" (PL-MARL).** arXiv:2607.22109 (Jul 2026), preprint for IEEE Wireless Communications Letters. Opened: https://arxiv.org/pdf/2607.22109 (text extracted).
- Learning: centralized MAPPO. The baseline is TAG-MAPPO, a topology-aware graph-attention MAPPO.
- Communication: sparse, aged signalling. Neighbour states arrive only every T_up in {5, ..., 50} s. A kinematic inference engine predicts neighbour states between updates, driven by Age of Information. Node failures are also injected.
- Agent-count transfer: YES, zero-shot from N = 4 to N = 20 with tasks scaled to constant density. Coverage is "competitive": a GRU baseline gets marginally higher coverage, and PL-MARL clearly beats TAG-MAPPO. Latency stays near-constant at about 0.5 ms.
- Area: fixed 1 km² (no map-size transfer).
- Domain: UAV communication-coverage of ground users. Caveat: a third-party review (https://pith.science/paper/2607.22109, seen only as a search snippet) flags implausible algebraic-connectivity values.

**UNVERIFIED leads (seen only in search snippets or recalled; not opened):**
- Ye et al., "Multi-Robot Active Mapping via Neural Bipartite Graph Matching," CVPR 2022 (https://openaccess.thecvf.com/content/CVPR2022/papers/Ye_Multi-Robot_Active_Mapping_via_Neural_Bipartite_Graph_Matching_CVPR_2022_paper.pdf). An RL method claimed to generalise to unseen robot counts.
- "Efficient Domain Coverage for Vehicles with Second-Order Dynamics via MARL," arXiv:2211.05952. Self-attention; a snippet says it was tested on unseen agent counts (5 and 7).
- TAG-MAPPO self-healing coverage, arXiv:2602.10029.
- MAGNNETO: I believe this is GNN+MARL for network traffic engineering, not robotics. Not opened; likely irrelevant for the robotics comparison.
- From memory, not searched: H2GNN (multi-robot exploration, RA-L 2022), MAANS / Yu et al. cooperative visual exploration (MAPPO-based), ARiADNE (Sartoretti, attention-based single-robot exploration). All UNVERIFIED.

## Which works show zero-shot generalisation to more robots and to larger environments, and by how much does performance hold?

### Takeaway
Only a few papers test both more robots and bigger maps together, at constant density: Li et al. (IROS 2020, 6× robots and 50×50 vs 20×20 grids, no noticeable degradation) and LPAC (T-RO 2025, 32 → 128 robots and 1024 → 2048 m, about 2× clairvoyant cost vs about 2.5–2.8× for CVT baselines). RL-trained works mostly show agent-count transfer only (GPG 3 → 100+, MARVEL 4 → 8, PL-MARL 4 → 20). Gosrich et al. find performance peaks at the training team size and degrades with distance from it, while still beating Lloyd's.

### Cited Findings
- Li et al.: trained on 10 robots in 20×20 maps; tested on 60 robots in 50×50 maps at preserved density, "no degradation of performance"; generalisation "to a factor of 6x... without noticeable performance deterioration" — [arXiv PDF 1912.06095](https://arxiv.org/pdf/1912.06095)
- Li et al.: policies trained on very small teams (4 robots) generalise more poorly because of idiosyncratic communication topologies — [arXiv PDF 1912.06095](https://arxiv.org/pdf/1912.06095)
- LPAC: trained on 32 robots in a 1024 m map. Tested on 8–64 robots: at least 20% better than decentralized CVT when robots and features are 32 or more, 9% worse with only 8 features. In 1024 → 2048 m maps with 32 → 128 robots, cost is about 2× clairvoyant vs about 2.5× (centralized CVT) and about 2.8× (decentralized CVT) — [arXiv HTML 2401.04855](https://arxiv.org/html/2401.04855)
- LPAC abstract: transfers "to larger environments with more robots"; imitation-trained; published in IEEE T-RO vol. 41 (2025) — [arXiv 2401.04855](https://arxiv.org/abs/2401.04855)
- Gosrich et al.: models trained on N in {5, 10, 20, 30}; best at the training N, degrading as N changes, but outperforming Lloyd's in all conditions; qualitative transfer to differently sized and non-convex environments — [arXiv PDF 2109.15278](https://arxiv.org/pdf/2109.15278)
- GPG: zero-shot transfer from 3 robots to "over hundred robots" (abstract, no metrics) — [arXiv 1907.03822](https://arxiv.org/abs/1907.03822)
- Spatial GNN coverage/exploration: generalises to "much larger maps and larger teams" than the expert can handle — [arXiv 2011.01119](https://arxiv.org/abs/2011.01119)
- MARVEL: trained with 4 agents on 90 m maps; 8 agents gives trajectory length 279 vs 311 for the best baseline, with 100% success — [arXiv HTML 2502.20217](https://arxiv.org/html/2502.20217)
- PL-MARL (MAPPO): trained at N = 4, deployed to N = 20 without retraining; coverage competitive but slightly below a GRU baseline; fixed 1 km² area — [arXiv PDF 2607.22109](https://arxiv.org/pdf/2607.22109)

### Inferences
- Constant-density scaling, where the map grows with team size, is the standard protocol in the strongest papers (Li, LPAC, PL-MARL). Transfer to a larger map with the same team size (sparser coverage) is rarely tested and probably harder.
- Most of the cleanest transfer evidence comes from imitation learning of a centralized expert (Li, Gosrich, LPAC, Tolstaya), not RL. There is little direct evidence for MAPPO-trained GNN policies transferring to larger maps. That is a gap a drone-search MARL project could fill.
- Transfer degrades away from the training team size (Gosrich) and is worse when training uses very few agents (Li). Training at moderate team sizes, or with randomised N, is a recurring recommendation.

### Gaps
- Exact success-rate tables for Li et al. Figs 4–5, and Gosrich Fig 7 values, were not extracted; they are heat maps or figures.
- I could not verify numbers for GPG (100+ robots), DGN transfer (none claimed), or the Spatial-GNN paper's train and test counts.
- I found no MAPPO plus GNN multi-UAV search or coverage paper that verifiably tests map-size transfer.

## What observation design enables map-size invariance (egocentric crops, fully convolutional maps, local perception maps)?

### Takeaway
The verified map-size-transferring works all use fixed-size egocentric local observations: a CNN over a local field-of-view crop (Li: r_FOV = 4 cells) or a downsampled egocentric multi-channel crop (LPAC: 256 m crop to 32×32, with importance, boundary and neighbour-offset channels). They also use range-limited K-hop GNN aggregation, so input size never depends on map size or team size. Graph-of-locations or viewpoint designs (Spatial GNN, MARVEL) are the alternative.

### Cited Findings
- Li et al.: each robot sees a local FOV map Z of size W_FOV × H_FOV (r_FOV = 4), encoded by a CNN; features shared via a GNN within r_COMM = 5 — [arXiv PDF 1912.06095](https://arxiv.org/pdf/1912.06095)
- LPAC: four egocentric 32×32 channels (importance, boundary, neighbour x and y offsets), from a 256 m × 256 m crop downsampled bilinearly; 3-layer CNN, then GNN, then MLP. Removing the neighbour maps significantly hurts performance — [arXiv HTML 2401.04855](https://arxiv.org/html/2401.04855)
- Spatial GNN: discretises the map into a graph of locations, exploiting spatial equivariance — [arXiv 2011.01119](https://arxiv.org/abs/2011.01119)
- MARVEL: graph attention over sampled viewpoint nodes with frontier-utility features; the critic is privileged with the full map — [arXiv HTML 2502.20217](https://arxiv.org/html/2502.20217)
- Gosrich: per-robot local sensing of the importance field within radius r, plus a K-hop GNN — [arXiv PDF 2109.15278](https://arxiv.org/pdf/2109.15278)

### Inferences
- For a grid-based drone search environment, an LPAC-style egocentric fixed-size crop works best, possibly with a coarse downsampled wider-context channel. It should include belief or importance, visited/boundary and neighbour-offset channels, with a GNN over in-range neighbours. A global-map input would break map-size invariance unless the network is fully convolutional.
- Neighbour-position channels appear important (LPAC ablation). They are a cheap addition even without a GNN.

### Gaps
- No verified paper ablates egocentric vs global vs fully convolutional observations specifically for map-size transfer.

## Do any include lossy or delayed communication, and probabilistic importance or belief maps?

### Takeaway
Lossy or delayed communication is mostly an acknowledged limitation. Li et al. assume instant communication; LPAC's text tests only position noise; MARVEL assumes perfect communication. The exceptions are the system papers (Blumenkamp et al. 2022: real ad-hoc wireless with asynchronous execution; Agarwal et al. 2023: asynchronous buffered loops, with packet-loss sweeps UNVERIFIED) and PL-MARL 2026 (sparse or aged signalling up to 50 s, with neighbour-state prediction). The importance fields in the coverage line (Gosrich, LPAC) are static, deterministic Gaussian mixtures, not Bayesian belief maps.

### Cited Findings
- Li et al. state they assumed communication "was achieved instantly without delay" and list time-delayed aggregation as future work — [arXiv PDF 1912.06095](https://arxiv.org/pdf/1912.06095)
- LPAC: comm radius 128 m; no packet loss or delay modelled in the text read; robust to position noise up to 15 m std; importance field is a static sum of Gaussians — [arXiv HTML 2401.04855](https://arxiv.org/html/2401.04855)
- Blumenkamp et al.: decentralized, asynchronous GNN execution over ROS2 ad-hoc communication; real deployment — [arXiv 2111.01777](https://arxiv.org/abs/2111.01777)
- Agarwal et al.: asynchronous multi-rate perception, communication and action modules with buffers; up to 20 real quadrotors and 100 simulated robots — [arXiv 2309.10164](https://arxiv.org/abs/2309.10164)
- PL-MARL: MAPPO-trained, signalling interval T_up from 5 to 50 s, neighbour prediction using Age of Information, node failures injected — [arXiv PDF 2607.22109](https://arxiv.org/pdf/2607.22109)
- MARVEL assumes perfect communication and a shared map — [arXiv HTML 2502.20217](https://arxiv.org/html/2502.20217)
- Gosrich: removing communication edges at test time severely reduces GNN performance (distribution shift) — [arXiv PDF 2109.15278](https://arxiv.org/pdf/2109.15278)

### Inferences
- GNN policies trained with perfect communication are fragile to link removal (Gosrich), so randomly dropping edges during training is a reasonable inductive step. No verified paper in this set does exactly that for coverage or search.
- A MAPPO drone-search policy with a probabilistic target-belief map, lossy range-limited links, and tested transfer to more drones and larger maps would combine elements that I found no single verified paper combining.

### Gaps
- The packet-loss sweep in arXiv:2309.10164 (0–100% loss, N = 20) is only in a search snippet; it was not confirmed on the opened abstract page.
- I found no verified work in this set using a Bayesian or probabilistic target-belief map inside a GNN coverage or search policy. Probabilistic search with GNNs may exist outside the searched set.
