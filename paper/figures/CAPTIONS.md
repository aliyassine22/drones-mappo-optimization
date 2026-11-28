# Proposed figure captions

All numbers are from `paper/FACTS.md`. Every figure is sized for `\includegraphics[width=\columnwidth]{figures/<name>.pdf}`.

## fig:overview (overview.pdf)
System overview. Three drones search a 42 × 42 m area for one drifting target, starting from a noisy reported position, and share scan records over a lossy radio (reliable, scattered, burst5, burst25 or off). One set of 2048 particles carries a global belief $b^*$ (all records) and one local belief $b_i$ per drone (its own and received records). The shared actor sees only its local belief. The centralised critic sees the global belief, never the true target. G1 replaces the sampled detection reward with the expected detection probability $q_t$ under $b^*$, uses the discount $\gamma(1-q_t)$ and weights PPO terms by the survival $s_t$. G2 (results pending) adds per-drone credit $D_i = q_t - q_t^{-i}$ with weight $w \in \{0.5, 1\}$ and a critic $V(s,i)$ with a one-hot drone ID.

## fig:g1 (g1_reward.pdf)
Sampled versus expected reward in one illustrative mission (schematic values, not a recorded run; the step cost $c = 0.001$ is not drawn). Top: B4's reward is zero until a lucky detection gives $+1$ and ends the episode. Bottom: G1's reward is the probability $q_t$ that the step's scans detect the target under the global belief. The training rollout does not stop; stopping is carried by the discount $\gamma(1-q_t)$ and the survival $s_t=\prod_{k<t}(1-q_k)$, which also weights the PPO terms. Both rewards give the same expected discounted return, and G1's return has lower variance (Rao–Blackwellization). We have not yet measured whether this also lowers gradient variance.

## fig:protocol (protocol.pdf)
Training and evaluation protocol. Each method is trained with seeds 0–3 for $2\times10^6$ joint steps (survival-weighted for G1) on training missions. Its final checkpoint is evaluated with sampled actions on the 1000 validation missions, each replayed under all five radio conditions (crossed design); the test splits are reserved and unused. Differences use a two-level bootstrap (seeds, then missions as clusters; 10,000 resamples), and a gain is claimed only when the 95% interval lies on the improving side and all 4 seeds agree.

## fig:results (results_bar.pdf)
Capped time to first detection (misses count as 50 s; lower is better) and detection rate on the validation split, with sampled actions. Learned methods show the mean over seeds 0–3 with error bars of ±1 SD over seeds. Scripted references are single values with no training seeds. The learned baselines B4–B7 sit at about the level of greedy B2. G1 reaches the level of the CEM planners: 13.05 ± 0.11 s, detection 0.957 ± 0.003, and G1 − B4 = −9.33 s [−10.52, −7.93] with 4/4 seeds agreeing.

## fig:curves (learning_curves.pdf)
Capped time in training rollouts (not evaluation) against PPO update for B4 and G1. Lines show the mean over seeds 0–3 of a 10-update trailing moving average; bands show the min–max over seeds. Curves stop at the last update that every seed reached (B4: 148; G1: 247). Each G1 update simulates more environment steps than a B4 update, because G1's training rollouts do not stop on detection (6.3e6 simulated steps, 2.0e6 survival-weighted), so the x-axis is not compute-matched. B4 is still improving when its $2\times10^6$-step budget ends; G1's curve has plateaued.
