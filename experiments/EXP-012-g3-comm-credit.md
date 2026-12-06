# EXP-012 G3 Communication Credit (send/silent action + counterfactual message credit)

- **Date / author:** 2026-12-06, implementation agent. This plan was written **before** any G3 code or run.
- **User approval:** "proceed with g3 in modal please" (2026-12-06). This answered the request to raise the Modal budget by about $10 for G3 (D-021).
- **Increment:** G3 (guide section 8). **Parent:** G1-T Time-Aligned Objective (D-018).
- **Task:** the private-reports variant (D-019).
- **Branch:** `feat/g3-comm-credit`.

## Hypothesis (guide G3)
If each drone can choose to send or stay silent, and is rewarded for messages that change a teammate's next decision toward where the target probably is, then the drones learn when talking is useful. They should search as fast as the parent, or faster, while sending fewer bytes under lossy links.

## What changes (flag `credit.communication`, off by default)
1. **Environment (`VecSearch(comm_action=True)`).** The action is (move/scan in 0..8, send in {0, 1}) per drone.
   - A sending drone transmits exactly the packet of the parent: its ring of the last 8 scan records, plus its private report record (bytes = 4 + 4 × records per link).
   - A silent drone transmits nothing on any of its links that step.
   - With every drone always sending, the environment is bit-identical to `comm_action=False` (regression test).
2. **Actor.** A second head with 2 logits (silent/send) on the same trunk. The joint log-probability and the entropy are the sums over the two heads. Actor inputs are unchanged: local observation only.
3. **Credit (guide G3, v1 myopic utility).** For each message delivered from i to j in step t:
   - o_j is the observation j will act on at t+1, built from j's local belief.
   - o'_j is the same observation with sender i's newly applied content removed: the records first delivered from i to j at step t, and i's report if it was first delivered then.
   - The removal is exact. A belief update adds a term to the log-weights, so it is subtracted again before renormalising. This is done before any resampling.
   - Score: C_i,t = Σ_{j≠i} 1[delivered] (Σ_a π(a|o_j) U*(a,j) − Σ_a π(a|o'_j) U*(a,j)) − λ · bytes_i,t
     - U*(a,j) = P_d Σ_p w*_p 1[‖x_p(t+1) − (pos_j + 1.7 m · dir(a))‖ ≤ R]. This uses the global belief after the step-t update (training-time only).
     - 1.7 m is the commanded step: 3.4 m/s × 0.5 s. The measured steady step is about 1.6 m.
     - π is the move/scan head of the current actor, without gradient.
   - bytes_i,t is the attempted bytes on both out-links whenever i sends, including blocked links and radio `off`. Sending always costs.
4. **Reward and critic.** Following the G2 pattern (guide: "single critic head on the mixed reward" before G4):
   - r_i,t = w_T r̃_t + w_C C_i,t, where r̃ is the G1-T reward;
   - V(s, i) critic (CentralCriticID, D-015);
   - the same survival discount and weights as G1-T.
   - Defaults from guide section 12: w_T = 1, w_C = 0.5, λ = 1e-5 per byte. λ was fixed before any run and is not tuned in this experiment.

### Deviation from the guide (provisional, OQ-G3-1)
The guide's payload is "up to 2 newest unsent records". I keep the parent's packet (whole ring plus report).
- With the guide's payload, a record sent into a blocked slot would be lost for good. That would change the channel as well as adding the choice, which makes two changes in one increment.
- With the parent's packet, always-send equals the parent environment exactly. G3 versus its parent then isolates the decision and the credit.
- Staying silent for a step loses nothing that the next packet does not carry, unless the drone stays silent for more than 8 scans.

## Arms (private variant, standard budget 2e6 steps, 256 missions, seeds 0–3, Modal T4)
| Label | Config | Purpose |
|---|---|---|
| `g1t_priv` | G1-T, `difficulty: private`, no comm action | parent on the variant |
| `g3a_priv` | G1-T + `comm_action`, team reward only (no credit, no byte cost) | ablation: the action without the credit |
| `g3_priv` | G1-T + `comm_action` + communication credit | G3 |

- All other settings equal the G1-T parent (configs/g1t_time_aligned.yaml plus `difficulty: private`).
- B4 on the private variant is not trained in this batch, to stay within the budget (about $2.50 to add later).
- Scripted references on the private variant already exist from EXP-007.

## Evaluation (guide section 9)
- Validation split (missions 20,000,000–20,000,999 × 5 radio conditions), fast physics, sampled actions (primary, D-004) and mode actions.
- No test split is used.
- Controls (guide G3): the actor of each comm arm is evaluated with its send head overridden to always-send and to never-send, on the same missions (sampled actions).

## Pre-registered decision rule
Statistics: two-level bootstrap over seeds and missions (`eval.compare`), 10,000 resamples. "Claim" means the 95% interval excludes 0 **and** all 4 seeds agree in sign. Metric 1 is capped time to first detection (s); metric 2 is bytes sent per mission.
1. **Keep G3** if both hold:
   - (a) G3 is non-inferior to its parent on capped time: upper end of the 95% interval of g3_priv − g1t_priv ≤ +0.30 s;
   - (b) G3 sends fewer bytes than its parent: claim on bytes sent (g3_priv − g1t_priv < 0).
   - A capped-time gain claim over the parent is reported as a stronger result.
2. **Credit attribution:** G3 − G3a on capped time and on bytes. The credit is credited with an effect only where there is a claim.
3. **Drop G3** if (a) fails, i.e. G3 is slower than the parent beyond the margin.
4. **Inconclusive** otherwise: (a) holds and (b) does not. Recorded as such; not stacked.
5. Controls, reported and not part of the rule:
   - learned send versus always-send and never-send for the same actor;
   - the value of communication for that actor (never − always).

## Tests (written before training)
- Flag off: B4, G1 and G1-T fingerprints unchanged (existing golden files).
- `comm_action=True` with every drone sending: observations, rewards and bytes are bit-identical to `comm_action=False` for 100 steps (standard and private).
- A silent drone delivers nothing, its teammates' remote maps and reports do not change, and it adds 0 bytes.
- Credit (guide G3 tests):
  - no delivery gives C_i = −λ·bytes;
  - a receiver policy that ignores the message (identical distributions) gives 0 contribution;
  - a message that moves the receiver toward higher global mass gives a positive contribution.
- The counterfactual removal is exact: removing what was just added gives back the pre-delivery weights.
- Actors never receive the global belief, link states or the true target. The comm head reads the same local observation.

## Pilot
1 seed (seed 900), 10 updates on Modal, no evaluation. The pilot checks:
- PPO diagnostics (approx-KL, clip fraction, entropy, explained variance);
- the scale of C_i against r̃;
- the send rate;
- time per update.

### Pre-run measurement (local CPU, untrained actor, 64 private missions, one rollout; not a result)
- The delivery gain is non-zero in about 4% of drone-steps, with |gain| ≤ 1e-5 at the 99th percentile.
- One send costs 8e-4 (80 bytes × λ).
- So, early in training, C_i is almost all byte cost (OQ-G3-3). λ stays at the pre-registered value.
- A G3 rollout took 18.5 s against 6.4 s for the parent on CPU: the extra cost is the counterfactual actor passes and the grids. The Modal pilot measures this on GPU.

## Budget
- About 12 runs at about $0.60–0.80 each, plus the pilot: about $8–10 projected.
- Spend before this batch: about $23.85 of the $30 credit (docs/COMPUTE.md).
- One Modal app per batch, at most 4 GPUs.

## Results
(not run yet)
