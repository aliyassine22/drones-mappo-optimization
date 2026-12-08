# Map-size invariance and team-size scaling for learned multi-robot exploration, coverage and search

Verification convention: "VERIFIED" means I opened the URL given and read the specific claim there (arXiv abstract, HTML or full PDF text). "UNVERIFIED" means the paper exists to my knowledge, or showed up in a search snippet, but I did not open a page that confirms the specific claim. Venues are listed only when the opened page states them. Otherwise the venue is marked "venue not confirmed".

## Q1. Which designs have shown zero-shot transfer to larger maps (and larger teams) in exploration, coverage and search, and how big was the jump?

### Takeaway
The biggest map-size jumps reported for exploration and coverage come from graph or waypoint action spaces with attention or GNN encoders that only look at local neighbourhoods:
- Tolstaya et al. trained on graphs of about 228 waypoints with 4 robots and tested on 5,659 waypoints with 10 to 100 robots.
- DARE (Cao et al.) trained on 640x480-cell dungeon maps and deployed on a 130 m x 100 m office and a 150 m x 150 m forest with no retraining.

Grid and CNN designs scale through egocentric, fixed-size multi-scale crops, so the input size stays bounded as maps grow. None of the grid papers I opened ran a clean controlled test of the "train 20x20, test 100x100" kind.

### Cited Findings

**Technique A: Frontier, graph and viewpoint action spaces with attention (ARiADNE family)**

How it works:
- A collision-free graph of candidate viewpoints is built over the known free space. Each node carries (x, y, utility = number of observable frontiers, visited flag).
- An attention encoder runs over the graph.
- A pointer-network decoder outputs one probability per neighbouring node. As a result, "the action space [depends] on the number of neighboring nodes," so the network naturally adapts to graphs where nodes have arbitrary numbers of neighbours.

Papers:
- **ARiADNE.** Y. Cao, T. Hou, Y. Wang et al. "ARiADNE: A Reinforcement learning approach using Attention-based Deep Networks for Exploration." arXiv:2301.11575, 2023 (venue not confirmed on the page; commonly cited as ICRA 2023, UNVERIFIED). [arXiv](https://arxiv.org/abs/2301.11575). VERIFIED (full PDF text read).
  - Training: random dungeon maps, each a 640x480 grid, sensor range 80 cells, with 900 uniformly distributed graph points.
  - Results: about 5% shorter trajectories than TARE Local on random test maps. It is also run in a ROS/Gazebo simulation where the sensor model differs "drastically" from training, and the paper still reports efficient decisions there.
  - Limitations from the paper: 2D only; uniform dense graph (the authors suggest a sparser graph); predictions can be wrong; shortest path in only 33 of the random scenarios.
- **DARE.** Y. Cao, R. Zhao, Y. Wang et al. "Deep Reinforcement Learning-based Large-scale Robot Exploration." arXiv:2403.10833, 2024 (page names no venue; commonly cited as RA-L 2024, UNVERIFIED). [arXiv HTML](https://arxiv.org/html/2403.10833). VERIFIED.
  - Transfer: trained on 640x480-cell dungeon worlds. Tested zero-shot on a 130 m x 100 m Gazebo office and a 150 m x 150 m Gazebo forest ("without retraining"), plus an 80 m x 10 m real lab.
  - Mechanism: "graph rarefaction" groups non-zero-utility nodes and keeps a minimal set using A* and line of sight (12 m sparse radius, 10 neighbours). Attention is masked to neighbours. A pointer output gives one probability per neighbour, so the authors claim the network generalises "to arbitrary graphs and scales without additional training."
  - Results in the office: about 12% better distance efficiency, 6% better time efficiency and about 60% lower compute than TARE.
  - Limitations: weaker outdoors because indoor structure does not transfer (it sometimes picks waypoints that look random); 2D action space; no motion constraints; about 3 days of training; relies on privileged ground-truth critic training; parameters retuned for hardware; multi-robot only as future work.
- **MARVEL (multi-agent).** J. Chiun, S. Zhang, Y. Wang et al. "MARVEL: Multi-Agent Reinforcement Learning for constrained field-of-View multi-robot Exploration in Large-scale environments." arXiv:2502.20217, 2025 (venue not confirmed). [arXiv HTML](https://arxiv.org/html/2502.20217v1). VERIFIED.
  - Training: 4 agents on 90 m x 90 m random maps.
  - Zero-shot team-size tests: 2, 4 and 8 agents on 100 unseen maps. Trajectory length to 99% coverage was 505 (2 agents), 357.5 (4 agents, about 14% better than NBVP) and 279 (8 agents, versus 311 for MMPF), with 100% success.
  - Also tested with unseen FoV (90 and 180 degrees) and sensor ranges (12 and 15 m) without retraining.
  - Design: masked graph attention encoder (6 layers); action = neighbouring waypoint x top-3 headings; SAC with a centralised critic that sees ground truth and attends over the other agents' node features.
  - Limitations: 2D; assumes perfect communication; synchronous training; does not lead on overlap ratio; map size is not scaled up in the tests.
- **IR2.** Tan et al. "IR2: Implicit Rendezvous for Robotic Exploration Teams under Sparse Intermittent Connectivity," 2024. Search snippet only: attention-based DRL with a sparse global graph plus a dense local graph centred on the robot, focused on small teams. [arXiv](https://arxiv.org/abs/2409.04730v1). UNVERIFIED (not opened).

**Technique B: Spatial GNN over a waypoint graph (coverage and exploration)**

- **Tolstaya et al.** E. Tolstaya, J. Paulos, V. Kumar, A. Ribeiro. "Multi-Robot Coverage and Exploration using Spatial Graph Neural Networks." arXiv:2011.01119 (v3, 2021; venue not confirmed on the page I read; commonly cited as IROS 2021, UNVERIFIED). [arXiv PDF](https://arxiv.org/pdf/2011.01119). VERIFIED (full text read).
  - Mechanism: robots and waypoints are nodes. The model drops global positions and keeps only relative information about nearby waypoints and robots. It is trained by imitating an OR-Tools VRP expert.
  - Transfer: trained on 4 agents with about 228 waypoints on average. Tested on a map of 5,659 waypoints (graph diameter 205) with teams of 10 to 100 agents, on both coverage and exploration. That is roughly 25x more waypoints and up to 25x more agents.
  - A larger receptive field (up to 19 GNN layers) matters most on graphs with a larger diameter. The model also transfers to a Unity simulation of 10 quadrotors.
  - Limitations:
    - Imitation of an expert that does not scale.
    - The action space is fixed at up to 4 neighbours, relying on a known maximum degree.
    - Symmetry pitfall: robots on the same waypoint "are likely to continue to travel together since the policy cannot disambiguate the agents." The authors work around it by forbidding two robots from moving to the same waypoint.
    - Conflicts are resolved by robot index priority.

**Technique C: Egocentric multi-scale (multi-resolution) maps (single agent, coverage and exploration)**

- **Jonnarth et al.** A. Jonnarth, J. Zhao, M. Felsberg. "Learning Coverage Paths in Unknown Environments with Deep Reinforcement Learning." arXiv:2306.16978 (v4, 2024; venue not confirmed). [arXiv HTML](https://arxiv.org/html/2306.16978v4). VERIFIED.
  - Design: coverage, obstacle and frontier maps, each egocentric (agent-centred, heading up). 4 scales with a scale factor of 4, each scale a 32x32 grid. The finest scale spans 1.2 m and the full stack spans 76.8 m. Cell count grows with log(d) instead of d².
  - Frontier trick: a coarse cell is marked frontier if any fine cell inside it is a frontier, so unexplored space stays visible at coarse scales.
  - Compute: about 40 ms per training step with 4 scales, versus 2,500 ms for one full-resolution map covering only 19.2 m.
  - Transfer: trained on random maps of 2.4 to 7.5 m (lawn mowing) and 9.6 to 15 m (exploration), evaluated on unseen Explore-Bench maps. There is no dedicated map-size generalisation experiment.
  - Limitations: the number of scales is fixed; the lidar feature is tied to the sensor; single agent only.
- **MAANS.** C. Yu, X. Yang, J. Gao et al. "Learning Efficient Multi-Agent Cooperative Visual Exploration." arXiv:2110.05734, ECCV 2022 (ECCV listing seen in search results: [ECVA](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/4906_ECCV_2022_paper.php)). Full text read at [ar5iv](https://ar5iv.labs.arxiv.org/html/2110.05734). VERIFIED.
  - Design: a CNN compresses each agent's agent-centric global map to a G x G = 8x8 feature grid. The Spatial-TeamFormer then alternates an Individual Spatial Encoder (self-attention over one agent's cells) with a Team Relation Encoder (attention across agents at each cell). Trained with MAPPO.
  - Team-size transfer: trained with N=2 and tested zero-shot with N=3 and N=4. On training scenes it beats RRT by about 18%. On test scenes it is mixed: at N=4 it takes 109.07 steps versus 101.90 for Voronoi.
  - Map-size transfer was not studied, and the input map size is inconsistent in the paper (480x480 vs 240x240).
  - Limitations: perfect communication; known start locations; 2 to 4 agents only; Habitat only; it uses two learned "position embeddings" to mark self versus partners rather than per-agent one-hot IDs.
- **Active Neural SLAM.** Chaplot et al., ICLR 2020: the local-plus-global egocentric map design that MAANS builds on. UNVERIFIED (not opened).

**Technique D: Spatial action maps and per-pixel Q maps (fully convolutional)**

- **Spatial Intention Maps.** J. Wu, X. Sun, A. Zeng et al. "Spatial Intention Maps for Multi-Agent Mobile Manipulation." ICRA 2021 (the arXiv page says "To appear at ICRA 2021"). [arXiv](https://arxiv.org/abs/2103.12710) and [PDF](https://arxiv.org/pdf/2103.12710). VERIFIED (full text read).
  - Design: each agent crops a local map from its global map, centred on and oriented to the agent. Channels: environment, agent states, shortest-path distance maps, and an intention map with other agents' planned paths rasterised as a linear ramp.
  - A fully convolutional residual DQN outputs a dense Q-value map, one pixel per navigation target (spatial action maps). Execution is decentralised and asynchronous. Teammate information enters as rendered map channels, not as per-agent slots, so the input does not depend on team size.
  - Bandwidth is low because agents broadcast waypoint lists rather than images.
  - Tested teams were 4 robots (homogeneous, or 2+2 heterogeneous) across Small and Large environments. Large environments with intention maps reached about 19.5 objects versus 11.9 to 16.6 without.
  - I found no team-size or map-size zero-shot experiment in the text I read.
- **Spatial Action Maps.** Wu et al., "Spatial Action Maps for Mobile Manipulation," RSS 2020, arXiv 2004.09141. UNVERIFIED (not opened in this session).

**Technique E: Fully convolutional and global-pooling CNNs for grid coverage**

- I found no verified paper that explicitly trains an input-size-agnostic FCN (global pooling or spatial softmax) on small exploration or coverage grids and reports a test on much larger grids. Search turned up Liu, Hu, Dong, "Decentralized Coverage Path Planning with Reinforcement Learning and Dual Guidance," arXiv:2210.07514. Its search snippet claimed it was trained on small areas and agent numbers and extends to larger maps and more agents. The abstract I opened ([arXiv](https://arxiv.org/abs/2210.07514)) does not state this, and the PDF was too large to fetch. The transfer claim is UNVERIFIED.

### Inferences
- In the papers I opened, the largest zero-shot map jumps all use (a) local, relative-position node features, (b) neighbourhood-masked attention or finite-hop GNNs, and (c) actions defined over neighbours (pointer or per-neighbour logits). Absolute coordinates and fixed global grids are what break transfer.
- Grid and CNN policies can be made scale-tolerant through egocentric fixed-size multi-scale crops (Jonnarth) or a fixed G x G pooled grid (MAANS). Both lose detail far from the agent, and neither paper shows a clean controlled map-size sweep.
- For a drone-search grid environment, the closest drop-in pattern is: egocentric multi-scale crop + FCN or spatial-action-map output (Wu), or egocentric crop + global average pool + a small MLP head.

### Gaps
- No verified grid-world paper reporting a controlled "train NxN, test kNxkN" sweep for multi-agent exploration or search.
- The ICRA 2023 venue for ARiADNE, the RA-L venue for DARE, and the IROS venue for Tolstaya are not confirmed on the pages I opened.
- PRIMAL / PRIMAL2 (MAPF, map-size and team-size variation) and Li et al.'s GNN MAPF (trained on 20x20) were not opened. UNVERIFIED.

## Q2. How do CTDE methods (MAPPO, MADDPG, SAC) build a centralised critic that accepts any number of agents?

### Takeaway
Replace the concatenated fixed-slot global state with a set function: per-agent and per-entity embeddings combined by attention or by permutation-invariant pooling or graph convolution, often combined with curriculum training over population size (EPC). Map-based alternatives render all agents into shared map channels (as in spatial intention maps) or use attention over agents at each map cell (MAANS).

### Cited Findings
- **EPC.** Q. Long, Z. Zhou, A. Gupta et al. "Evolutionary Population Curriculum for Scaling Multi-Agent Reinforcement Learning." ICLR 2020 (the PDF header reads "Published as a conference paper at ICLR 2020"). [arXiv](https://arxiv.org/abs/2003.10423) and [PDF](https://arxiv.org/pdf/2003.10423). VERIFIED.
  - Population-invariant critic: Q_i(x, a_1..a_N) = h_i([g_i(f_i(o_i, a_i)), v_i]), where v_i = attention over {f_j(o_j, a_j), j ≠ i}. A second attention module pools entities of each type inside each observation. The same attention design is used in the policy.
  - Curriculum: start small and double N by cloning agents each stage. In food collection, for example, the population grows to 6, 12 and finally 24 agents.
  - Evolutionary selection keeps several agent sets per stage, with crossover, mutation and selection, because agents tuned to the small population "may not adapt well to the scaled environment."
  - Built on MADDPG. It is reported to beat baselines more as N grows.
- **PIC.** I.-J. Liu, R. A. Yeh, A. G. Schwing. "PIC: Permutation Invariant Critic for Multi-Agent Deep Reinforcement Learning." CoRL 2019. [arXiv](https://arxiv.org/abs/1911.00025). VERIFIED (abstract only).
  - The critic gives identical output under any agent permutation, scales to about 30x more agents than prior methods, and improves MPE test reward by 15 to 50%.
  - That it is built with graph convolution is UNVERIFIED from the abstract.
- **MARVEL (CTDE, SAC).** The critic uses the policy's graph encoder, then attends with other agents' node features (current and next step, given their actions) as key and value pairs. The design accepts a variable number of agents, but the paper does not test the critic at other team sizes. [arXiv HTML](https://arxiv.org/html/2502.20217v1). VERIFIED.
- **MAANS (MAPPO).** Team-size handling comes from parameter sharing plus attention over the agent set (Team Relation Encoder), with self and partner marked by two learned embeddings. The paper does not say clearly how the MAPPO value network is centralised. [ar5iv](https://ar5iv.labs.arxiv.org/html/2110.05734). VERIFIED.
- **MAPPO paper.** C. Yu, A. Velu, E. Vinitsky et al. "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games." arXiv:2103.01955 (v4, 2022; venue not stated on the page; NeurIPS 2022 Datasets and Benchmarks per common citation, UNVERIFIED). [arXiv HTML](https://arxiv.org/html/2103.01955). VERIFIED.
  - Value input: agent-specific global state (AS = global state concatenated with agent i's local observation) and feature-pruned (FP) variants. The env-provided state "omits important local data such as agent ID."
  - Death masking: a dead agent's value input is a zero vector plus its agent ID.
  - Parameter sharing is used for homogeneous agents, and the effective batch size grows with N.
  - These designs are fixed-N per map. The paper gives no variable-N critic.
- **Spatial intention maps** put teammates into the observation as rendered map channels, so a per-pixel FCN Q-function needs no per-agent slots. [arXiv PDF](https://arxiv.org/pdf/2103.12710). VERIFIED.
- **MAAC** (Iqbal & Sha 2019, attention critic) is cited by EPC as prior art for attention-based critics ([EPC PDF](https://arxiv.org/pdf/2003.10423)). The MAAC paper itself was not opened. UNVERIFIED.
- UPDeT (Hu et al., ICLR 2021, transformer policy across agent counts) and mean-field MARL were not opened. UNVERIFIED.

### Inferences
- A minimal team-size-agnostic MAPPO critic for a map-based task can take either of two forms:
  - **Map-shaped.** Critic input = global maps (coverage, belief, obstacles) + an "agent occupancy" channel and optional "agent intention" channel; FCN + global pool → V. N enters only through rasterised channels.
  - **Set-shaped.** A shared per-agent encoder φ(o_j) gives embeddings; ego-attention (query = agent i, keys and values = all agents) or mean/max pooling, concatenated with a global map embedding, gives V_i.
- The MAPPO death-masking trick, which relies on agent IDs, is the main place IDs enter the critic. A variable-N design should instead mask padded or dead agents in the attention or pooling.

### Gaps
- No opened paper directly evaluated a MAPPO centralised critic trained at N and tested at a larger N in exploration or search. MARVEL and MAANS test the actor zero-shot; the critic is only needed for training.
- PIC's internal architecture was not verified beyond the abstract.

## Q3. Pitfalls (agent-ID one-hots, symmetry breaking without IDs, credit dilution) and the recommended minimal changes to a fixed-size CNN actor with an ID one-hot and a fixed-channel critic

### Takeaway
A one-hot agent ID fixes the input width at N_max and lets agents learn ID-specific roles that do not exist at other team sizes. Successful scalable designs replace IDs with relative or egocentric encodings, "self vs other" markers, rendered teammate positions and intentions, and attention or pooling over the agent set. Symmetry is then broken by egocentric observations, stochastic policies, intention sharing or explicit conflict rules.

### Cited Findings
- MAPPO relies on agent ID for agent-specific value inputs and death masking, and notes that agent-specific features help when agents take different roles (3s5z vs 3s6z). That coupling between IDs and roles is exactly what fails to transfer when N changes. [arXiv HTML](https://arxiv.org/html/2103.01955). VERIFIED.
- MAANS replaces per-agent IDs with two learned embeddings, "self" vs "partner," and zero-shot transfers from N=2 to N=3 and N=4, though results on test scenes are mixed. [ar5iv](https://ar5iv.labs.arxiv.org/html/2110.05734). VERIFIED.
- Symmetry failure without IDs: in Tolstaya et al., robots on the same waypoint "are likely to continue to travel together since the policy cannot disambiguate the agents." The fix was a rule against two robots moving to the same waypoint, with index-priority conflict resolution. [arXiv PDF](https://arxiv.org/pdf/2011.01119). VERIFIED.
- Symmetry and conflict reduction through intention sharing: rendered intended paths reduce collisions, give smoother coordination at doorways, and produce emergent division of labour. [arXiv PDF](https://arxiv.org/pdf/2103.12710). VERIFIED.
- MARVEL feeds an "agent occupancy" node feature and attends over other agents' current and next positions in the critic. This is a form of credit assignment that does not need IDs. [arXiv HTML](https://arxiv.org/html/2502.20217v1). VERIFIED.
- Curriculum pitfall: policies tuned for a small population "may not adapt well" to larger ones. EPC's evolutionary selection across stages addresses this. [EPC PDF](https://arxiv.org/pdf/2003.10423). VERIFIED.
- Credit dilution with larger teams: I found no opened paper that quantifies this directly for exploration or search. MAPPO notes that batch size scales with N under parameter sharing ([arXiv HTML](https://arxiv.org/html/2103.01955)). VERIFIED for that statement only.

### Inferences (recommended minimal changes, my synthesis from the verified designs above)
1. **Remove the agent-ID one-hot from the actor.** Encode self through egocentric centring (crop centred on the agent), a "self" channel, and an "other agents" channel. Optionally add teammates' intended targets or paths as a channel (spatial intention maps). If roles must differ, use a binary self/other embedding (MAANS) rather than N-way IDs.
2. **Make the actor's input bounded and size-invariant.** Use a fixed-size egocentric crop at full resolution plus 1 to 3 coarser downsampled egocentric layers covering the whole map (Jonnarth-style multi-scale, with "any frontier/unknown in the coarse cell" max-pooling so information is not lost). Alternatively, use an FCN with global average or max pooling before the head, or a spatial-action-map head that outputs per-cell logits and is therefore defined on any H x W.
3. **Make the critic team-size-agnostic.** Either (a) a map-shaped critic (global belief, coverage and obstacle maps + an agent-count-free occupancy channel; FCN + global pool), or (b) a set-shaped critic (shared per-agent encoder + ego-attention or mean pooling over agents + global-map embedding, with masking for padded or dead agents instead of an ID-plus-zero-vector death mask).
4. **Normalise map-size-dependent quantities.** Express positions relative to the agent, scale rewards per cell or per target, and set episode horizons per area. This is inferred, not directly verified in a paper.
5. **Train with a curriculum over N and map size.** Train on mixed or randomised team sizes and map sizes, or grow them stage-wise (EPC doubling: 3→6→12→24), so the policy never overfits a single population.
6. **Handle symmetry explicitly.** Use stochastic policies, intention broadcasting, and anti-collision or anti-duplication rules (Tolstaya), rather than relying on IDs.

### Gaps
- No verified paper ablating "agent-ID one-hot vs no ID" for team-size transfer in exploration or search.
- No verified quantitative study of credit dilution as N grows in coverage or search MAPPO; difference rewards and counterfactual baselines (e.g. COMA) were not researched here.
- No verified paper using spatial softmax specifically for map-size invariance in exploration.
