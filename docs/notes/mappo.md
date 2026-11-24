# MAPPO notes (Phase 0)

Sources are listed in §6, with what was and was not read directly. Statements marked *(own reasoning)* are derived here, not taken from a source.

## 1. Summary

**Policy gradient.** PPO follows `E[∇ log π(a|o) · A]`. `A` says how much better the action was than the policy's average. Environment rewards reach the actor only through `A`, so a method that changes the reward, the discount or the credit changes `A` and can leave the PPO loss alone.

**PPO.** Reusing one batch for several gradient steps is data-efficient, but on the plain objective it "often leads to destructively large policy updates" (PPO §2.1). PPO clips the probability ratio so a sample stops pushing once its ratio has moved by ε in the direction its advantage favours. In the paper's test, no clipping scored −0.39 and ε = 0.2 scored 0.82 (normalized, 7 MuJoCo tasks × 3 seeds, Table 1).

**GAE.** Advantages are an exponentially weighted average of k-step estimates built from TD errors. λ sets how far the estimate relies on observed rewards rather than on the critic.

**MAPPO.** PPO for a Dec-POMDP with a shared reward. Parameters are shared across homogeneous agents. The actor sees `o_i`; the critic also sees global state and is used only in training. IPPO is the same algorithm with a local critic input. The paper's five suggestions (v4, §5): (1) normalize value targets; (2) give the critic both global and agent-specific features; (3) use at most 10 epochs on hard tasks (15 on easy ones) and avoid minibatch splits; (4) keep ε under 0.2; (5) use large batches. Death masking (a zero vector plus agent ID as critic input) is also recommended. It should not be needed here because any crash ends the episode (to be confirmed in the Phase 1 audit).

**Why plain MAPPO gives blind team credit** *(own reasoning)*. With one shared reward and an agent-agnostic `V(s)`, every drone gets the *same* `A_t`. A drone that duplicated a scan is credited like the finder. Only `log π(a_i|o_i)` differs between drones, so separating them takes many samples. A per-agent critic input (agent ID, `o_i`) changes the baseline but not the shared reward. This is the gap G2 and G4 target.

## 2. Equations

Advantages `A` and returns `R` are constants (no gradient) in the losses. Expectations are over time steps, missions and drones.

**Ratio and clipped objective** (PPO eq. 7; minimized form)
```
ρ_t    = π_θ(a_t | o_t) / π_θ_old(a_t | o_t)
L_clip = −E[ min( ρ_t A_t, clip(ρ_t, 1−ε, 1+ε) A_t ) ]
```
**Full MAPPO loss** (shared actor θ, centralized critic φ, separate networks)
```
L(θ, φ) = L_clip + c_v · E[(V_φ(s_t) − R_t)²] − c_e · E[ H(π_θ(·|o_t)) ]
```
PPO eq. 9 is the same objective written to be maximized: `L_CLIP − c1·L_VF + c2·S`. MAPPO's critic loss also clips the value change and takes the **max** of the clipped and unclipped squared errors (App. A). The guide uses the unclipped form.

**GAE**
```
δ_t = r_t + γ V(s_{t+1}) (1 − done_t) − V(s_t)
A_t = δ_t + γ λ (1 − done_t) A_{t+1}          (= Σ_l (γλ)^l δ_{t+l} up to episode end)
R_t = A_t + V(s_t)                             (critic target)
```
The GAE paper gives the sum (eq. 16). The recursion is its backward form. If the network predicts normalized values, un-normalize `V` before computing δ, and normalize `R` before the value loss.

**CTDE.** Training uses `π_θ(a_i|o_i)` and `V_φ(s)`. Execution uses `π_θ(a_i|o_i)` only.

**Worked example** (γ = 0.9, λ = 0.5, r = [0, 0, 1], V = [0.5, 0.6, 0.7], terminal after t = 2)

| t | δ_t | A_t | R_t |
|---|---|---|---|
| 2 | 1 − 0.7 = 0.3 | 0.3 | 1.0 |
| 1 | 0 + 0.9·0.7 − 0.6 = 0.03 | 0.03 + 0.45·0.3 = 0.165 | 0.765 |
| 0 | 0 + 0.9·0.6 − 0.5 = 0.04 | 0.04 + 0.45·0.165 = 0.11425 | 0.61425 |

## 3. The four questions (guide §3.3)

### Q1. Why does the clip stop destructive updates?

The batch was collected under `π_old`, so the surrogate is only trustworthy near ρ = 1. Without a constraint, the optimizer can raise it by moving ρ far away. The clip removes the reward for doing so, and the `min` keeps the gradient whenever moving further would make the objective worse:

| | ρ < 1−ε | inside | ρ > 1+ε |
|---|---|---|---|
| A > 0 | gradient on (pulls ρ back up) | on | **zero** |
| A < 0 | **zero** | on | gradient on (pushes ρ back down) |

So `L_clip` is a pessimistic lower bound on the unclipped surrogate and equals it to first order at ρ = 1 (PPO §3).

**It is not a hard bound** *(own reasoning)*. Zero gradient is not a restoring force: shared weights and other samples can still carry ρ outside the interval. That is why we also limit epochs, clip gradient norms and log approx-KL and clip fraction. Use `approx_kl = E[(ρ − 1) − log ρ]`, the lower-variance form recommended in the 37-details post.

### Q2. What does λ trade off in GAE?

Bias against variance, through how much we trust the critic.

- **λ = 0:** `A_t = δ_t`. Low variance, but biased unless `V` is the true value function.
- **λ = 1:** `A_t = Σ γ^l r_{t+l} − V(s_t)`. No bias from an inaccurate `V`, but high variance, because every later reward adds noise.

γ is a different knob: γ < 1 biases the gradient of the undiscounted objective *even with a perfect critic*, while λ < 1 adds bias *only when the critic is wrong* (GAE §3). Intermediate λ in [0.9, 0.99] usually worked best in the paper (§7). In our task, luck in the +1 detection reward is exactly the kind of noise that large λ lets through. G1 removes that source, but leaves the noise from exploration, other drones and radio losses.

### Q3. Why may the critic see global state but the actor may not?

The actor is what flies. At execution a drone has only its own observations and received messages, so a policy that needs anything else cannot run. The critic is discarded after training.

It is also safe for learning *(own reasoning)*: given `o_i`, the sampled `a_i` is independent of the rest of `s`, so `E[∇ log π(a_i|o_i) · b(s)] = b(s) ∇ Σ_a π(a|o_i) = 0`. A baseline that depends on privileged state changes variance, not the expected gradient. Two limits: this covers the subtracted `V(s_t)`, but the *bootstrapped* `V(s_{t+1})` inside δ does bias the gradient when λ < 1 and `V` is wrong. It also needs the critic's input to be rich enough, including time for a finite horizon (Q4).

Project rules that follow: no actor input may contain the global belief, the true target, link states or unreceived scans. The critic may see the exact global **belief** but not the true **target**, whose position would make the value depend on luck again (guide §13.3).

### Q4. Where exactly would a different reward or discount enter?

Only in the advantage and return computation, before any gradient step:

1. **Reward:** `r_t` in `δ_t`. A per-agent reward gives per-agent `δ_{i,t}` and `A_{i,t}`, and needs a per-agent value `V(s, i)`.
2. **Discount:** in *two* places, the bootstrap term of `δ_t` **and** the recursion. Changing only one gives a wrong estimator.
3. **Critic:** indirectly through `R_t = A_t + V(s_t)`, so the target and the value normalizer's statistics follow.
4. **Unchanged:** `L_clip`, the ratio, the entropy term and the actor inputs.

| Change | Entry point |
|---|---|
| G1 | `r_t → r̃_t = q_t − c`, `γ(1−done_t) → γ̃_t (1 − crash_or_timeout_t)` with `γ̃_t = γ(1−q_t)` |
| G2 | `r_t → r_{i,t}` in δ |
| G3 | `C_{i,t}` as a reward stream, **plus** a new send/silent action whose log-prob joins ρ (joint prob = product of the two heads) |
| G4 | one δ and one recursion per stream, normalized then summed into one `A_{i,t}` |
| B6 | `r_t → r_t + γΦ(s') − Φ(s)` |
| G5 | the critic function only; no change to the reward, the discount or the recursion |
| G6 | the weights of the streams in `A_{i,t}` |

G1 with the new discount:
```
δ_t = r̃_t + γ̃_t (1 − e_t) V(s_{t+1}) − V(s_t)
A_t = δ_t + γ̃_t λ (1 − e_t) A_{t+1}            e_t = crash_or_timeout_t
```
*Check (own reasoning).* With fixed q = [0.1, 0.3, 0.05, 0.4], γ = 0.995, c = 0.001 and no crashes, the sum `Σ_t γ^t Π_{k<t}(1−q_k) (q_t − c)` (expected return of +1 on detection, −c on every step including the detecting one, ending on detection) and the backward recursion `G_t = r̃_t + γ̃_t G_{t+1}` both give 0.6325539. A 400,000-episode simulation of sampled detections gives 0.6340, consistent with its sampling error (about 0.0008). This shows the identity for one fixed q sequence; it is not a test of any project code. Policy randomness does not break it: conditional on an all-miss history, the next belief does not depend on which detection would have been drawn.

**Horizon.** Step 100 is a real end of the task, so treating it as terminal (as the guide does) is correct provided the critic knows the time; otherwise `V` mixes states with different steps remaining. See OQ-4.

## 4. Where the guide differs from the papers

The guide wins. These are recorded so later results are read correctly.

| Item | Guide §12 | Source |
|---|---|---|
| Minibatches | 4 | MAPPO: avoid splitting (1 in most tasks) |
| Clip ε | 0.2 | MAPPO: keep under 0.2 (0.05 and 0.2 both adopted on SMAC) |
| Grad-norm clip | 0.5 | 37 details: 0.5; MAPPO Table 7: 10.0 |
| Value loss | MSE, unclipped | MAPPO: Huber (δ = 10) in Table 7, squared error with value clipping in App. A (the paper is inconsistent) |
| γ / λ | 0.995 / 0.95 | MAPPO and IPPO: 0.99 / 0.95 |
| Entropy coeff. | 0.01 → 0.001 | MAPPO (Hanabi): 0.015 |
| Approx-KL | gate < 0.03 | 37 details: stay below 0.02 |

Two source caveats. IPPO normalizes advantages once per batch and reports that per-minibatch normalization was worse, while the 37-details post normalizes per minibatch; see OQ-2. IPPO's printed value-clip (its eq. 6) uses `min`, unlike MAPPO's `max`; I did not check its code, so do not copy it.

## 5. Implementation checklist for Phase 4

- Orthogonal init: √2 for hidden layers, 0.01 for the policy head, 1 for the value head; zero biases. Adam eps 1e-5, linear learning-rate decay.
- Separate actor and critic networks; drone-ID one-hot for the shared actor.
- Value normalization (PopArt or running mean/std). MAPPO found it never hurt and often helped.
- Shuffle without replacement each epoch. For a GRU actor use sequential minibatches, stored initial hidden states and state resets at episode ends.
- Assert ρ = 1 and approx-KL = 0 before the first gradient step of each update.
- Log approx-KL, clip fraction, entropy, explained variance, value loss. (Explained variance is a guide requirement; it was not found in the 37-details post.)

## 6. Sources and what was read

| Source | Read |
|---|---|
| PPO, arXiv 1707.06347v2 | Directly, from extracted PDF text: abstract to §6.2, hyperparameter tables partially (the text layout is garbled) |
| GAE, arXiv 1506.02438 | Via a reading agent on the full ar5iv text |
| MAPPO, arXiv 2103.01955v4 (4 Nov 2022) | Via a reading agent on the arXiv HTML, including Tables 5–19 and App. A, C |
| IPPO, arXiv 2011.09533 | Via a reading agent on the full ar5iv text |
| 37 PPO details (ICLR blog track 2022) | Via a reading agent; the Procgen appendix and end of the Recommendations were only summarized |

For the four agent-read sources the numbers above are the agents' extractions. I did not open those pages myself. Not found by those agents: action masking and layer norm in MAPPO, and whether IPPO appends an agent ID to its inputs.
