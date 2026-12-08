# Method names (use these alongside the codes)

| Code | Name | What it is | Status |
|---|---|---|---|
| B1 | **Sweep** (lawnmower) | Scripted: each drone sweeps its own sector in a fixed pattern | baseline |
| B2 | **Greedy** | Scripted: each drone flies to and scans the most likely unsearched cell | baseline |
| B2r | **Radio-aware Greedy** | Greedy, but also uses teammates' scans received over the radio | baseline |
| B3 | **CEM-tuned Scripted** (transit / lookahead / miss-likelihood) | Scripted local-search rules with 6 parameters tuned offline by the cross-entropy method; the strongest non-learned reference | baseline |
| B4 | **MAPPO** (vanilla) | Learned: shared policy, central critic, team reward = +1 only on a lucky detection | baseline |
| B5 | **IPPO** (independent critics) | Like MAPPO, but each drone's critic sees only its own view | baseline |
| B6 | **MAPPO + Entropy Shaping** | MAPPO plus a bonus for reducing the uncertainty of the belief map | baseline |
| B7 | **MAPPO + COMA Baseline** | MAPPO with a learned per-drone counterfactual ("what if I had acted otherwise") baseline | baseline |
| G1 | **Expected-Detection Reward** (ours) | Reward = probability the scans find the target (no luck); survival discount; survival-weighted losses | kept (EXP-002) |
| G1-T | **Time-Aligned Objective** (ours) | G1 with a per-step time cost and no time discount, so training optimises the evaluation metric (exactly in expectation under the belief) | **kept, current best** on the standard task (EXP-008). The gain comes from the time cost (EXP-010); not shown on the hard task (EXP-009) |
| G2 | **Per-Drone Credit** (ours) | G1 plus each drone's own marginal contribution D_i; critic knows which drone | inconclusive, not stacked (EXP-003) |
| G3 | **Communication Credit** (planned) | Drones choose send/silent; a message is rewarded by how much it improves the receiver's decision | next, on the private-reports variant |
| G4 | **Multi-Head Critic** (planned) | Separate value heads for team, individual and communication rewards | only if G3 is kept |
| G5a / G5b | **Network-Aware Critic** (planned) | Critic sees link states and message ages (G5a), then uses graph attention (G5b) | after G3 |
| G6 | **Credit Annealing** (planned) | Fade the communication reward out over training to keep the team objective | only if G3 is kept |
| G1-T-NoID | **ID-Free Actor** (scalable teams) | G1-T whose shared actor has no drone-ID input, so one network runs any number of drones | S1a, EXP-011 (planned) |
| — | **Pooled Critic** (scalable teams) | Critic with fixed-width inputs for any team size (mean/max of local beliefs, drone-count map) | S1b, EXP-012 (planned) |

## Task variants
| name | what changes |
|---|---|
| standard | the original task |
| hard | scan radius 2.4 m (was 3.4), report noise 9.0 m (was 6.8) (EXP-004) |
| mm_pd60 / mm_r30 / mm_sigma9 / mm_drift2 | model mismatch, evaluation only: the TRUE detection probability, scan radius, report noise or drift differs, while every model assumes standard (EXP-006) |
| private | each drone gets its own noisy report, shareable only over the radio; communication matters here (EXP-007) |
