# Foundations: parameter sharing, mean-field, mean/set embeddings, attention and transformer policies for variable agent counts

Verification method: arXiv abstract pages were opened with WebFetch. Full PDFs from arXiv (and the ALA 2017 site) were downloaded and converted with pdftotext, and the relevant passages were read directly. Metadata came from the arXiv API. Figures were not readable, so any result shown only in a plot is described qualitatively. Every entry below was opened. Unverified items are listed under Gaps.

## Per-paper verified records

### 1. Gupta, Egorov, Kochenderfer (2017): parameter sharing (PS-TRPO) and a curriculum over the number of agents
- **Citation:** Jayesh K. Gupta, Maxim Egorov, Mykel Kochenderfer. "Cooperative Multi-agent Control Using Deep Reinforcement Learning." Presented at the Adaptive and Learning Agents (ALA) workshop at AAMAS 2017. Published in AAMAS 2017 Workshops Best Papers, LNCS/LNAI 10642, pp. 66–83, DOI 10.1007/978-3-319-71682-4_5. The workshop PDF was opened: [ALA2017 PDF](https://ala2017.cs.universityofgalway.ie/papers/ALA2017_Gupta.pdf). The DOI and LNAI volume were confirmed only from search-result metadata ([Springer DOI link](https://link.springer.com/doi/10.1007/978-3-319-71682-4_5)); the Springer page itself was not opened.
- **Mechanism:** One decentralized policy is shared by all homogeneous agents and trained on every agent's experience. Behaviour can still differ between agents because each receives different observations. The paper chose this protocol because it was "the most scalable approach" of the three it compared. The base algorithm is TRPO (PS-TRPO); DQN and DDPG variants are compared. [ALA2017 PDF](https://ala2017.cs.universityofgalway.ie/papers/ALA2017_Gupta.pdf)
- **Agent-count transfer:** Multi-walker uses a curriculum over the number of agents, from 2 to 10. Tasks are sampled from a Dirichlet distribution over the curriculum, and the weight shifts to the next task once a reward threshold is reached. The paper notes that decentralized policies "can be evaluated on tasks with any number of cooperating agents." In Fig. 7, the curriculum curve is one policy evaluated at varying agent counts; the other curves are policies trained and evaluated at one fixed count. The exact numbers are in a plot and could not be read. This is curriculum transfer, not zero-shot extrapolation beyond the trained range. [ALA2017 PDF](https://ala2017.cs.universityofgalway.ie/papers/ALA2017_Gupta.pdf)
- **Map-size transfer:** Not demonstrated. Pursuit is run on grids of several sizes (16×16 with 8 pursuers and 30 evaders; an example 32×32 with 20 and 20), but each is trained separately. [ALA2017 PDF](https://ala2017.cs.universityofgalway.ie/papers/ALA2017_Gupta.pdf)
- **Domain:** Pursuit-evasion (grid), Waterworld, Multi-Walker. These became the SISL environments.
- **PPO/MAPPO-based:** No (TRPO). It is, however, the direct ancestor of PPO/MAPPO parameter sharing.

### 2. Terry et al. (2020): parameter sharing with "agent indication"
- **Citation:** J. K. Terry, Nathaniel Grammel, Sanghyun Son, Benjamin Black, Aakriti Agrawal. "Revisiting Parameter Sharing in Multi-Agent Deep Reinforcement Learning." arXiv:2005.13625 (first version 27 May 2020, latest v8). The arXiv metadata lists no peer-reviewed venue. [arXiv](https://arxiv.org/abs/2005.13625)
- **Mechanism / claim:** The paper formalizes "agent indication": tagging each observation with an agent-specific signal so that one shared network can represent different per-agent policies. It proves this allows convergence to optimal policies. It also gives methods (observation and action padding) for applying parameter sharing to agents with heterogeneous observation or action spaces. Experiments compare agent-indication schemes for image observations. [arXiv PDF](https://arxiv.org/pdf/2005.13625)
- **Agent-count or map-size transfer:** Not studied.
- **Relevance:** This is the main theoretical reference for the trade-off at the centre of this note. An agent ID (or a one-hot over a fixed N) breaks symmetry, but it ties the input to a fixed agent set. Dropping the ID keeps the policy independent of agent count, but limits it to policies that are symmetric given the observations.
- **PPO-based:** The experiments use standard deep RL learners. The specific learners were not extracted (see Gaps).

### 3. Hüttenrauch, Šošić, Neumann (2019, JMLR): mean feature embeddings for swarms
- **Citation:** Maximilian Hüttenrauch, Adrian Šošić, Gerhard Neumann. "Deep Reinforcement Learning for Swarm Systems." JMLR 20(54):1–31, 2019 (submitted 7/18, published 2/19). Also arXiv:1807.06613. [arXiv](https://arxiv.org/abs/1807.06613), [PDF](https://arxiv.org/pdf/1807.06613)
- **Mechanism:** Neighbouring agents are treated as samples from a distribution. The policy receives the empirical mean of a feature map over neighbours. Three feature maps were tested: histogram, RBF, and an end-to-end neural network. The resulting input is invariant to permutation and to the number of agents. The base algorithm is TRPO, adapted to a parameter-sharing homogeneous swarm following Gupta et al. The state space is fixed at x, y ≤ 100, either walled or toroidal. [PDF](https://arxiv.org/pdf/1807.06613)
- **Agent-count transfer (zero-shot, demonstrated):**
  - Rendezvous, global observability: trained with 20 agents, executed with 100. The neural-network embedding of the extended set was still the quickest at reducing inter-agent distance.
  - Rendezvous, local observability: trained with 20, executed with 10. Performance "decreases due to the lower chance of agents seeing each other," but communication still helped.
  - Pursuit evasion: trained with 10 pursuers, tested with 5, 20 and 50. More agents gave quicker capture for all methods. With fewer agents (5), all methods struggled, because the learned encircling strategy left gaps the evader could escape through.
  - [PDF](https://arxiv.org/pdf/1807.06613)
- **Map-size transfer:** Not demonstrated (world fixed at 100×100).
- **PPO-based:** No (TRPO).

### 4. Yang et al. (2018, ICML): mean-field MARL
- **Citation:** Yaodong Yang, Rui Luo, Minne Li, Ming Zhou, Weinan Zhang, Jun Wang. "Mean Field Multi-Agent Reinforcement Learning." ICML 2018 (full paper, long talk). arXiv:1802.05438. [arXiv](https://arxiv.org/abs/1802.05438)
- **Mechanism:** Each agent's Q-function is approximated as a function of its own action and the mean action of its neighbours. This turns many-agent interaction into an agent-versus-mean-agent interaction, giving MF-Q and MF-AC. Experiments: Gaussian squeeze, Ising model, and a mixed battle game with 64 vs 64 agents. [arXiv PDF](https://arxiv.org/pdf/1802.05438)
- **Agent-count or map-size transfer:** Not demonstrated in the text I read. Policies are trained at a fixed scale.
- **Known failure (from a third party):** In EPC's cooperative Food Collection task, the mean-field method "performs even worse than the original MADDPG," because the "local approximation assumption in the mean-field approach does not hold" when agents must act on the global team state. [EPC PDF](https://arxiv.org/pdf/2003.10423)
- **PPO-based:** No (Q-learning and actor-critic).

### 5. Hu et al. (ICLR 2021): UPDeT
- **Citation:** Siyi Hu, Fengda Zhu, Xiaojun Chang, Xiaodan Liang. "UPDeT: Universal Multi-agent Reinforcement Learning via Policy Decoupling with Transformers." Published as a conference paper at ICLR 2021 (stated in the PDF header). arXiv:2101.08001. [arXiv](https://arxiv.org/abs/2101.08001), [PDF](https://arxiv.org/pdf/2101.08001)
- **Mechanism:** A transformer encodes each observed entity as a token. Policy decoupling splits the action space into action groups, each matched to an observation entity (for example, "attack enemy j" is matched to enemy j's token), and Q-values for each group are read from that entity's output embedding. Input and output sizes therefore scale with the number of entities and the network needs no change. An ablation that disrupts the entity-to-action-group pairing loses the gains. UPDeT was combined with VDN, QMIX and QTRAN (value-based, not PPO). [PDF](https://arxiv.org/pdf/2101.08001)
- **Agent-count transfer:** On SMAC marines, trained on 3m then continued on 5m and 7m, and the reverse (7m→5m→3m), with the architecture fixed. Time to converge was "at least 10 times less than the GRU-based model and 100 times less than training from scratch." The paper states "a strong generalization ability without finetuning." The zero-shot win rates (Fig. 5) are only in a plot and were not extracted. Large-scale runs (10m_vs_11m, 20m_vs_21m, MAgent 64 vs 64) are in Appendix E. [PDF](https://arxiv.org/pdf/2101.08001)
- **Third-party check:** In REFIL's multi-task SMAC comparison, "QMIX (UPDeT) surprisingly underperforms in 2 of 3 settings." [REFIL PDF](https://arxiv.org/pdf/2006.04222)
- **Map-size transfer:** Not separately studied. SMAC map changes are coupled with unit-count changes.
- **Domain:** SMAC, MAgent. **PPO-based:** No.

### 6. Long et al. (ICLR 2020): Evolutionary Population Curriculum (EPC)
- **Citation:** Qian Long, Zihan Zhou, Abhinav Gupta, Fei Fang, Yi Wu, Xiaolong Wang. "Evolutionary Population Curriculum for Scaling Multi-Agent Reinforcement Learning." ICLR 2020 (stated in the PDF header). arXiv:2003.10423. [arXiv](https://arxiv.org/abs/2003.10423), [PDF](https://arxiv.org/pdf/2003.10423)
- **Mechanism:**
  - Architecture: a population-invariant self-attention Q-function and policy. Each agent attends over the other agents' embeddings, plus a separate attention per entity type within an observation, which together give the "Att-MADDPG" architecture. The base algorithm is MADDPG.
  - Curriculum: stage-wise, doubling the agent count by cloning agents. Each stage keeps K parallel sets of agents, which go through mix-and-match (crossover), MARL fine-tuning (mutation), and selection of the most adaptable sets.
  - [PDF](https://arxiv.org/pdf/2003.10423)
- **Agent-count transfer:**
  - Curriculum (few-shot fine-tuning) scales: Grassland 3-2 → 6-4 → 12-8 → 24-16 sheep-wolves (10^5 episodes in stage 1, then 5×10^4 per stage). Adversarial Battle 4-4 → 8-8 → 16-16. Food Collection N = 3 → 6 → 12 → 24.
  - At scale 24-16, EPC sheep earn "10x more rewards than the best baseline sheep without curriculum training."
  - Att-MADDPG (attention only) "generally boosts" MADDPG. Vanilla PC matches Att-MADDPG at small scale but pulls ahead as the population grows. Fine-tuned agents start at a much higher score than training from scratch.
  - Zero-shot: the best policies at the largest scale were applied directly to an environment with a doubled population (by self-cloning). EPC kept "a large advantage" over vanilla-PC and Att-MADDPG. The numbers are in Fig. 10 only.
  - [PDF](https://arxiv.org/pdf/2003.10423)
- **Map-size transfer:** Not explicitly studied. All environments are 2D continuous particle worlds, and the arena size is not described as scaling.
- **Domain:** MPE (particle world), fully observable. **PPO-based:** No (MADDPG).

### 7. Agarwal, Kumar, Sycara (2019 arXiv; AAMAS 2020 extended abstract): shared agent-entity graph with attention
- **Citation:** Akshat Agarwal, Sumit Kumar, Katia Sycara. "Learning Transferable Cooperative Behavior in Multi-Agent Teams." arXiv:1906.01202 (4 June 2019). [arXiv](https://arxiv.org/abs/1906.01202), [PDF](https://arxiv.org/pdf/1906.01202)
- **Venue:** A search result reports an AAMAS 2020 3-page extended abstract (Auckland), with Mike Lewis as an additional author ([CORE listing](https://core.ac.uk/download/324186278.pdf)). This is UNVERIFIED: the CORE PDF was not opened. A CMU master's thesis (CMU-RI-TR-19-10) has the same title, also from search results only.
- **Mechanism:** Agents and environment entities are vertices of a shared graph. Entity message passing uses scaled dot-product attention (128-dim queries, keys and values) to build a fixed-size representation; agent-to-agent communication also uses attention. All parameters are shared across homogeneous agents and there is no agent ID. Training is end-to-end with PPO, fully decentralized. [PDF](https://arxiv.org/pdf/1906.01202)
- **Agent-count transfer:**
  - Curriculum: M = 3 → 5 → 7 → 10 agents, moving on at an 85% success threshold. With entity message passing, coverage reached 10 agents. Without it (zero-padding to a maximum of 10 landmarks), the restricted-communication team failed at M = 5 and the unrestricted team failed at M = 7.
  - Zero-shot: a policy trained with M = 5 was evaluated at M−3 … M+3 with no fine-tuning (Table 4, success %; columns M−3, M−2, M−1, M, M+1, M+2, M+3):

    | Task / communication | M−3 | M−2 | M−1 | M=5 | M+1 | M+2 | M+3 |
    |---|---|---|---|---|---|---|---|
    | Coverage, unrestricted | 89 | 95 | 93 | 98 | 83 | 65 | 41 |
    | Coverage, restricted | 84 | 92 | 99 | 99 | 99 | 95 | 74 |
    | Formation, unrestricted | 1 | 9 | 98 | 100 | 91 | 21 | 1 |
    | Formation, restricted | 1 | 68 | 99 | 99 | 34 | 30 | 8 |
    | Line, unrestricted | 0 | 0 | 57 | 99 | 81 | 45 | 16 |
    | Line, restricted | 0 | 16 | 76 | 99 | 45 | 16 | 8 |

  - Performance falls off sharply beyond ±1 agent on formation and line, where the target geometry depends on M. Coverage, a "go to a distinct landmark" task, holds up best.
  - [PDF](https://arxiv.org/pdf/1906.01202)
- **Map-size transfer:** Not studied.
- **Domain:** MPE-style coverage, formation and line control. **PPO-based:** Yes (PPO, shared actor-critic).

### 8. Iqbal et al. (ICML 2021): REFIL
- **Citation:** Shariq Iqbal, Christian A. Schroeder de Witt, Bei Peng, Wendelin Böhmer, Shimon Whiteson, Fei Sha. "Randomized Entity-wise Factorization for Multi-Agent Reinforcement Learning." ICML 2021 (camera-ready per arXiv comment). arXiv:2006.04222. [arXiv](https://arxiv.org/abs/2006.04222), [PDF](https://arxiv.org/pdf/2006.04222)
- **Mechanism:** QMIX extended with multi-head attention over entities, so one model handles a variable number of agents and entities. An auxiliary "imagined" objective randomly partitions entities into sub-groups, computes per-agent utilities that use only in-group entities (via attention masks), and mixes them to reconstruct the return. This encourages reusable sub-group value components. Only one attention layer is allowed at decentralized execution, so information from unseen agents cannot leak through seen ones. The best mix weight is intermediate: training only on random factorization collapses. [PDF](https://arxiv.org/pdf/2006.04222)
- **Agent-count generalization:** Multi-task training, not held-out extrapolation:
  - 3-8sz: symmetric teams of 3–8 Zealots and Stalkers, 39 tasks.
  - 3-8csz: 0–2 Colossi plus 3–6 Stalkers and Zealots, 66 tasks.
  - 3-8MMM: 66 tasks.
  - A task is sampled each episode. REFIL beat all ablations and baselines (QMIX-Attention, mean- and max-pooling, EMP, UPDeT, ROMA, Qatten, QTRAN variants) on average win rate. Its gain came from a slower decline in performance as task size grows.
  - I found no zero-shot test on agent counts outside the training range.
  - [PDF](https://arxiv.org/pdf/2006.04222)
- **Domain:** SMAC (modified for variable entities), plus a toy grid task. **PPO-based:** No (QMIX).

### 9. Wen et al. (NeurIPS 2022): Multi-Agent Transformer (MAT)
- **Citation:** Muning Wen, Jakub Grudzien Kuba, Runji Lin, Weinan Zhang, Ying Wen, Jun Wang, Yaodong Yang. "Multi-Agent Reinforcement Learning is a Sequence Modeling Problem." 36th Conference on Neural Information Processing Systems (NeurIPS 2022), per the PDF footer. arXiv:2205.14953. [arXiv](https://arxiv.org/abs/2205.14953), [PDF](https://arxiv.org/pdf/2205.14953)
- **Mechanism:** An encoder-decoder transformer over the sequence of agents. Using the multi-agent advantage decomposition theorem, the decoder generates actions autoregressively, each agent conditioned on the actions of the agents before it in an arbitrary order (one permutation per iteration). Training is on-policy with a PPO clipped objective (Eq. 5). The paper notes that HAPPO-style baselines "assume fixed number of agents." [PDF](https://arxiv.org/pdf/2205.14953)
- **Agent-count transfer (zero-shot and few-shot):**
  - SMAC setup: pre-trained on 8 tasks (3m, 8m_vs_9m, 10m_vs_11m, 25m, 3s_vs_3z, 2s3z, 3s5z, MMM; 10M examples total). Tested on 6 harder tasks (5m_vs_6m, 8m, 27m_vs_30m, 2s_vs_1sc, 1c3s5z, MMM2) using 0%, 1%, 5% and 10% new data.
  - Zero-shot was ≈0% win rate on almost every target. The exceptions were 8m (100%) and one target at 3.1%.
  - With 5–10% data MAT recovered strongly on several targets, for example 27m_vs_30m (a larger team) reaching 100% at 5% data.
  - A pretrained MAPPO was also reported, and it matched MAT on 8m and 27m_vs_30m in the extracted numbers.
  - Caveat: pdftotext misaligned the table's row labels. The 8m = 100% zero-shot value is unambiguous; the mapping of the other rows should be checked against the PDF.
  - Multi-agent MuJoCo: a HalfCheetah model was transferred to 6 disabled-joint variants. The agent count is not changed there.
  - [PDF](https://arxiv.org/pdf/2205.14953)
- **Map-size transfer:** Not separately studied.
- **Domain:** SMAC, MA-MuJoCo, Bi-DexHands, GRF. **PPO-based:** Yes (PPO-clip objective; compared with MAPPO and HAPPO).

### 10. Additional agent-count-agnostic methods (verified)
- **MAAC (actor-attention-critic):**
  - Citation: Shariq Iqbal, Fei Sha. "Actor-Attention-Critic for Multi-Agent Reinforcement Learning." ICML 2019. arXiv:1810.02912. [arXiv](https://arxiv.org/abs/1810.02912)
  - Mechanism: centralized critics with shared attention that select relevant information from the other agents. The critic input grows linearly in N, not quadratically as in MADDPG.
  - Transfer: I did not find agent-count transfer experiments. It is a scalability-of-training result. [PDF](https://arxiv.org/pdf/1810.02912)
  - Algorithm: off-policy SAC-style actor-critic, not PPO.
- **PIC (permutation-invariant critic):**
  - Citation: Iou-Jen Liu, Raymond A. Yeh, Alexander G. Schwing. "PIC: Permutation Invariant Critic for Multi-Agent Deep Reinforcement Learning." CoRL 2019. arXiv:1911.00025. [arXiv](https://arxiv.org/abs/1911.00025)
  - Mechanism: a graph-convolution critic with pooling over agents (GNN-based, so outside this note's non-graph scope; included only as the canonical invariant critic). Its parameter count does not grow with N.
  - Results: 15–50% higher test reward than MADDPG. MPE was scaled to 200 agents, where MADDPG fails. These are training-at-scale results, not count transfer. [PDF](https://arxiv.org/pdf/1911.00025)
  - Algorithm: DDPG-based.
- **SMACv2:**
  - Citation: Benjamin Ellis, Jonathan Cook, Skander Moalla, Mikayel Samvelyan, Mingfei Sun, Anuj Mahajan, Jakob N. Foerster, Shimon Whiteson. "SMACv2: An Improved Benchmark for Cooperative Multi-Agent Reinforcement Learning." NeurIPS 2023 Datasets and Benchmarks Track. arXiv:2212.07489. [arXiv](https://arxiv.org/abs/2212.07489)
  - Key finding: an open-loop policy conditioned only on the timestep and agent ID gets non-trivial win rates on many original SMAC maps. SMAC therefore does not require observation-conditioned policies.
  - Benchmark design: team compositions (unit types) and start positions ("reflect" and "surround") are randomized each episode. Per-scenario team sizes are 5v5, 10v10, 20v20, 10v11 and 20v23, so the agent count is fixed within a scenario.
  - Baselines: MAPPO, QMIX and others. MAPPO ≈ IPPO, suggesting little benefit from the centralized state.
  - [PDF](https://arxiv.org/pdf/2212.07489)
- **SHPPO (2024, PPO-based, zero-shot scalability):**
  - Citation: Xudong Guo, Daming Shi, Junjie Yu, Wenhui Fan. "Heterogeneous Multi-Agent Reinforcement Learning for Zero-Shot Scalable Collaboration." arXiv:2404.03869 (v2, Oct 2024). The header format suggests an IEEE journal submission; the venue is unverified. [arXiv PDF](https://arxiv.org/pdf/2404.03869)
  - Mechanism: a shared PPO actor with one "heterogeneous layer" whose weights a hypernetwork generates from a learned per-agent latent. This gives role diversity without an agent ID and without per-agent networks.
  - Zero-shot results, SMAC MMM2 (unit-mix code 721_831), trained on the original task:

    | Target task | SHPPO | MAPPO (shared) | HAPPO |
    |---|---|---|---|
    | 711_731 | 5.6 | 5.1 | 2.5 |
    | 621_821 | 77.5 | 75.2 | 56.8 |
    | 821_831 | 82.5 | 95.1 | 12.5 |
    | 731_831 | 95.6 | 97.5 | 31.8 |

  - In the 8m_vs_9m-trained block, the extracted rows read SHPPO 70.2 and MAPPO (shared) 42.5 on 10m_vs_11m. This uses the same row order as the first block, which is likely but not certain.
  - GRF 3_vs_1_with_keeper → 4_vs_1, score rate: SHPPO 90.1, MAPPO (shared) 61.2.
  - Takeaway: plain shared-parameter MAPPO is a strong zero-shot baseline when the added agents increase homogeneity, and it is weaker on role-dependent tasks.
  - [arXiv PDF](https://arxiv.org/pdf/2404.03869)
- **LA-QTransformer / PIT:**
  - Citation: Tianze Zhou, Fubiao Zhang, Kun Shao et al. "Cooperative Multi-Agent Transfer Learning with Level-Adaptive Credit Assignment." arXiv:2106.00517. This is what a search result had labelled "Population Invariant agent with Transformer."
  - Mechanism: proposes a Population Invariant agent with Transformer (PIT) for coordination transfer across SMAC scenarios with variable agent numbers, plus a curriculum with increasing agent counts. Only the abstract and introduction were read. [arXiv PDF](https://arxiv.org/pdf/2106.00517)

## Which demonstrated zero-shot transfer to more agents, and how well did performance hold?

### Takeaway
Zero-shot transfer to more agents was demonstrated by Hüttenrauch et al. (20→100 rendezvous, 10→20/50 pursuit), Agarwal et al. (5→6/7/8), EPC (largest scale → 2× population), UPDeT (SMAC marines, qualitative), SHPPO (SMAC/GRF, +1–2 units) and MAT (mostly fails zero-shot on harder SMAC maps). Performance holds well when the task is additive or density-friendly: coverage, rendezvous, pursuit with more pursuers, homogeneous marine fights. It degrades fast when the optimal joint behaviour depends on N, such as formation or line geometry, role allocation, or harder SMAC maps. Few-shot fine-tuning or a curriculum recovers most of the loss.

### Cited Findings
- **Hüttenrauch et al.:**
  - Mean-embedding TRPO policies trained with 20 agents ran with 100 agents (rendezvous, global observation) and the NN mean embedding was still the best. [JMLR/arXiv PDF](https://arxiv.org/pdf/1807.06613)
  - Pursuit policies trained with 10 pursuers captured faster with 20 or 50, but all methods struggled with 5 (gaps in the encircling formation). [JMLR/arXiv PDF](https://arxiv.org/pdf/1807.06613)
- **Agarwal et al.:** PPO plus an attention entity graph trained at M = 5 gave zero-shot success at M+1/+2/+3 of 83/65/41% (coverage, unrestricted communication), 99/95/74% (coverage, restricted), 91/21/1% (formation, unrestricted) and 81/45/16% (line, unrestricted). [arXiv PDF](https://arxiv.org/pdf/1906.01202)
- **EPC:** Policies from the largest training scale, applied to a doubled population, kept "a large advantage" over Att-MADDPG and vanilla-PC (numbers only in Fig. 10). Via fine-tuning curricula, EPC sheep earned 10× more reward than the best non-curriculum baseline at 24-16. [EPC PDF](https://arxiv.org/pdf/2003.10423)
- **UPDeT:** Transfer across 3m↔5m↔7m used one fixed architecture, "a strong generalization ability without finetuning," and was ≥10× faster to converge than a GRU baseline and 100× faster than from scratch. [UPDeT PDF](https://arxiv.org/pdf/2101.08001)
- **MAT:**
  - Pre-trained on 8 SMAC tasks and tested zero-shot on 6 harder ones, it reached about 0% except 8m (100%). With 5–10% new data it reached strong win rates on several targets, such as 27m_vs_30m (100% at 5%). [MAT PDF](https://arxiv.org/pdf/2205.14953)
  - A pretrained MAPPO was competitive in the same table. [MAT PDF](https://arxiv.org/pdf/2205.14953)
- **SHPPO:** Zero-shot from MMM2 to variants with one more Marine or Marauder: shared-parameter MAPPO 95.1% and 97.5% vs SHPPO 82.5% and 95.6%. From 8m_vs_9m to 10m_vs_11m: SHPPO 70.2% vs MAPPO (shared) 42.5% (row order inferred). [SHPPO PDF](https://arxiv.org/pdf/2404.03869)
- **Gupta et al.:** One PS-TRPO policy trained with a 2–10 agent curriculum on multi-walker was evaluated across agent counts (Fig. 7). [ALA2017 PDF](https://ala2017.cs.universityofgalway.ie/papers/ALA2017_Gupta.pdf)

### Inferences
- In all of these papers, zero-shot transfer is strongest for a small increase (+1 to 2× agents) and on tasks where extra agents add redundancy (coverage, rendezvous, pursuit). Multi-UAV search, where agents split up to cover an area, is closer to coverage than to formation, which is favourable for zero-shot scaling.
- Plain parameter-shared MAPPO (no ID, entity-invariant input) is a credible zero-shot scaling baseline (SHPPO's table, MAT's MAPPO-pretrain column). It should be the control before adding attention or transformers.
- **Map-size transfer:** none of the core papers isolated map or arena size as a transfer axis. SMAC "map" changes are confounded with unit count, and Hüttenrauch and EPC use fixed arenas. This is a gap the drone project could fill.

### Gaps
- UPDeT's and EPC's zero-shot numbers are only in figures, which were not readable from the text.
- MAT Table 2 row labels were misaligned in extraction; check each target's numbers against the PDF.
- SHPPO's second-block row order was inferred.
- No paper in this set tests map-size generalization independently of agent count.

## What architectural choice made it possible?

### Takeaway
Three families provide agent-count invariance, all with shared parameters and no fixed-N agent ID:
- **Symmetric pooling:** mean feature embeddings (Hüttenrauch) and mean action (mean-field). Pooling over neighbours makes the input size independent of N.
- **Attention over entity tokens:** EPC, Agarwal, UPDeT, REFIL and MAAC. Attention handles variable sets and focuses on relevant entities. UPDeT adds an entity-to-action-group output head, so the action space can also grow with N.
- **Sequence models:** MAT treats agents as tokens with autoregressive action decoding. SHPPO restores heterogeneity via latent-conditioned hypernetwork layers instead of IDs.

### Cited Findings
- **Parameter sharing:** Gupta et al. picked it because it was the most scalable of the three schemes they compared, and the policy can be evaluated "with any number of cooperating agents." [ALA2017 PDF](https://ala2017.cs.universityofgalway.ie/papers/ALA2017_Gupta.pdf)
- **Mean feature embedding:** the empirical mean of NN features over neighbours. It beat histogram and RBF features and also beat moment statistics (mean, std, skew, kurtosis) on pursuit with 50 agents. [PDF](https://arxiv.org/pdf/1807.06613)
- **EPC:** chose self-attention for both policy and critic so they are "population-invariant," taking "an arbitrary number of agents." Att-MADDPG alone already improved on MADDPG. [EPC PDF](https://arxiv.org/pdf/2003.10423)
- **Agarwal et al., entity message passing vs padding:** the attention-based entity message passing transferred through a 3→10 curriculum. Fixed zero-padding to a maximum of 10 entities needed more samples at M = 3 and failed at M = 5 (restricted communication) or M = 7 (unrestricted). [PDF](https://arxiv.org/pdf/1906.01202)
- **UPDeT:** gains depend on pairing each observation entity with its action group; an ablation that disrupts the pairing loses them. [PDF](https://arxiv.org/pdf/2101.08001)
- **REFIL:** entity attention plus random sub-group factorization improved multi-task SMAC (3–8 agents) over attention-only QMIX and mean or max pooling. [PDF](https://arxiv.org/pdf/2006.04222)
- **MAT:** an encoder-decoder over agents with a PPO-clip objective that handles a "changing number of agents," unlike HAPPO's per-agent networks. [PDF](https://arxiv.org/pdf/2205.14953)
- **SHPPO:** all parameters are shared except a hypernetwork-generated heterogeneous layer, which yields roles without IDs and "adapt[s] effectively to varying scales." [PDF](https://arxiv.org/pdf/2404.03869)
- **Agent indication:** shown to allow representing optimal non-symmetric policies with one shared network, but it requires disjoint or tagged observations. [Terry et al. PDF](https://arxiv.org/pdf/2005.13625)

### Inferences
- For a MAPPO drone-search policy: an entity-set observation (other drones and targets as tokens) with mean or attention pooling, no fixed one-hot agent ID, and a critic that is also set-based (as in EPC or MAAC) is the minimal design consistent with this literature.
- A UPDeT-style entity-matched action head only matters if actions refer to entities. For grid-movement actions, a fixed action head is fine.

### Gaps
- No head-to-head comparison of mean pooling vs attention vs transformer was found for zero-shot agent scaling under PPO. REFIL compares pooling vs attention only in multi-task value-based training.

## Known failure modes when scaling

### Takeaway
The documented failure modes are:
- Loss of symmetry-breaking or role differentiation without agent IDs.
- Strategies tuned to the training N that do not re-plan for a new N (formation geometry, encircling gaps, role reassignment).
- Mean-field approximation breaking when global coordination matters.
- Padding-based fixed inputs failing to transfer.
- Zero-shot collapse on harder or qualitatively different tasks (MAT on SMAC).
- Benchmarks such as original SMAC that do not even require observation-conditioned policies.

### Cited Findings
- **Agent IDs and symmetry:** shared policies "cannot learn different policies" unless agent indication is added. Indication also blocks parameter sharing over heterogeneous spaces without padding. [Terry et al. PDF](https://arxiv.org/pdf/2005.13625)
- **SHPPO on homogeneity:**
  - Without heterogeneity, agents in a shared policy "will have similar strategies and simply form a circle." [SHPPO PDF](https://arxiv.org/pdf/2404.03869)
  - Role assignment changes with team size, so adaptive role policies are needed for zero-shot scaling. [SHPPO PDF](https://arxiv.org/pdf/2404.03869)
- **Strategy fitted to the training N:**
  - Hüttenrauch: with fewer pursuers than trained, the circle around the evader had "too large gaps between the agents through which the evader can escape." [PDF](https://arxiv.org/pdf/1807.06613)
  - Agarwal: formation and line zero-shot success fell to 1–21% at M+2/M+3 (unrestricted communication), because the target polygon or line spacing depends on M. [PDF](https://arxiv.org/pdf/1906.01202)
  - EPC: agents trained at one scale "may not adapt well to the scaled environment," because within-stage training incentivizes agents "to overfit a particular population," which motivates evolutionary selection. [EPC PDF](https://arxiv.org/pdf/2003.10423)
- **Mean-field:** collapsed in cooperative Food Collection when the population grew, doing worse than MADDPG, because the local mean-action approximation does not hold under global team coordination. [EPC PDF](https://arxiv.org/pdf/2003.10423)
- **Padding:** zero-padded fixed-size observations failed when the team grew from 3 to 5 (restricted communication). [Agarwal PDF](https://arxiv.org/pdf/1906.01202)
- **Transformers, zero-shot:** MAT's zero-shot win rate on harder unseen SMAC tasks was about 0% except 8m; it needed 5–10% fine-tuning data. [MAT PDF](https://arxiv.org/pdf/2205.14953)
- **Attention depth:** REFIL allows only one attention layer at decentralized execution, to avoid propagating information from unseen agents (a partial-observability constraint on deeper set models). REFIL also collapses if trained only on random factorization. [REFIL PDF](https://arxiv.org/pdf/2006.04222)
- **Benchmark validity:** open-loop policies that observe only agent ID and timestep reach non-trivial win rates on original SMAC. Transfer claims made on SMAC v1 may reflect memorized action sequences. [SMACv2 PDF](https://arxiv.org/pdf/2212.07489)

### Inferences
- For drone search, the likely failure when scaling N is over-concentration or redundant coverage, if the policy learned spacing tuned to the training density, and a mismatch between fixed sensing radius and density on a larger map.
- A curriculum over N (Gupta, Agarwal, EPC) or training on a mixture of N (REFIL-style multi-task) is the standard mitigation. Evaluation should include N both above and below the training count.

### Gaps
- Not verified: the ASN (Action Semantics Network) paper (my guessed arXiv ID was wrong) and the Terry et al. venue (possibly an ALA workshop; not confirmed).
- No source here quantifies map-size scaling failures.
- Additional 2025–2026 set or transformer MARL generalization papers (e.g. arXiv:2502.17046 MA2RL, arXiv:2506.05527 N-agent ad hoc teamwork) appeared only in search results and were not opened, so they are UNVERIFIED.
