# Method names (use these alongside the codes)

| Code | Name | What it is |
|---|---|---|
| B1 | **Sweep** (lawnmower) | Scripted: each drone sweeps its own sector in a fixed pattern |
| B2 | **Greedy** | Scripted: each drone flies to and scans the most likely unsearched cell |
| B2r | **Radio-aware Greedy** | Greedy, but also uses teammates' scans received over the radio |
| B3 | **CEM-tuned Scripted** (transit / lookahead / miss-likelihood) | Scripted local-search rules with 6 parameters tuned offline by the cross-entropy method; the strongest non-learned reference |
| B4 | **MAPPO** (vanilla) | Learned: shared policy, central critic, team reward = +1 only on a lucky detection |
| B5 | **IPPO** (independent critics) | Like MAPPO, but each drone's critic sees only its own view |
| B6 | **MAPPO + Entropy Shaping** | MAPPO plus a bonus for reducing the uncertainty of the belief map |
| B7 | **MAPPO + COMA Baseline** | MAPPO with a learned per-drone counterfactual ("what if I had acted otherwise") baseline |
| G1 | **Expected-Detection Reward** (ours) | Reward = probability the scans find the target (no luck); survival discount; survival-weighted losses |
| G2 | **Per-Drone Credit** (ours) | Expected-Detection Reward + each drone's own marginal contribution D_i; critic knows which drone |
| G3 | **Communication Credit** (planned) | Drones choose send/silent; a message is rewarded by how much it improves the receiver's decision |
| G4 | **Multi-Head Critic** (planned) | Separate value heads for team, individual and communication rewards |
| G5a / G5b | **Network-Aware Critic** (planned) | Critic sees link states and message ages (G5a), then uses graph attention (G5b) |
| G6 | **Credit Annealing** (planned) | Fade the individual and communication rewards out over training to keep the team objective |
| *_hard | **Hard task** | Same method on the harder variant: scan radius 2.4 m (was 3.4), report noise 9.0 m (was 6.8) |
