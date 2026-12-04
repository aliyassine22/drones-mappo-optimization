# Paper facts sheet: the only allowed source of numbers and claims

Every agent working on the paper must follow these rules:
1. **Every number in the paper comes from this file**, or from the files it cites: `experiments/EXP-00*.md`, `results/exp00*/`, `docs/DECISIONS.md`. Do not round differently and do not invent numbers.
2. **Do not claim more than the experiment records claim.** Keep the caveats: validation split only (the test splits are unused), 4 seeds, 2e6-step budget, B4 not converged, exploratory analyses labelled as such.
3. **G2 is finished: inconclusive** (EXP-003, D-017; not stacked). Use the numbers in the G2 section below.
4. **No author names, emails or affiliations.** Use "Anonymous authors".
5. **Cite with the keys in `paper/refs.bib`.** If a key you need is missing, add a TODO comment `% CITE-NEEDED: <description>` and use `\cite{TODO}`. Do not fabricate bibliography entries.

## Task (guide §1, docs/IMPLEMENTATION_GUIDE.md)
- 3 quadrotor drones; 42 × 42 m area; one drifting target; 100 steps of 0.5 s (50 s horizon).
- The team gets a noisy reported target position (σ = 6.8 m, standard task) and a noisy drift estimate.
- Actions: 8 compass moves (3.4 m/s) or scan. A scan has radius 3.4 m and detects the target with probability 0.75 when in range; there are no false positives.
- Crash: −1 reward, the episode ends. Step cost c = 0.001. Detection gives +1 and ends the episode.
- Drones share scan records over a lossy radio. Five conditions: reliable, scattered, burst5, burst25, off.
- Belief: a particle filter with 2048 particles. All viewers (a global belief plus one per drone) start from the same particle draw. Each viewer then keeps its own weights and resamples its own copy (ESS < N/4) on its own random stream, so a drone's belief never depends on scans it has not received. It is exact under delayed records. Drifts are drawn from N(d̂, 0.04²I) truncated to the prior box, with uniform initial weights. Actors see only their own local belief, own scans and received records. The critic may see the global belief, never the true target.
- Hard variant (radius 2.4 m, σ 9.0): run in EXP-004 (QA PASS WITH NOTES); results below.

## Learning setup
- MAPPO (shared CNN actor; centralised CNN critic on the critic state), PPO clip 0.2, γ = 0.995, λ = 0.95, 5 epochs, 4 minibatches, lr 1e-3 with linear decay, entropy coefficient 0.01 → 0.001, max grad-norm 10 (joint), 256 missions per rollout. This is "setting E", chosen in EXP-000 (D-001), and every method uses the same setting.
- Budget: 2e6 joint (mission) steps per run. For G1 the budget counts survival-weighted steps (D-012).
- Seeds 0–3 for every method (D-008, D-010). B4 and B5 also have a seed 4 (supplementary).
- Compute: Colab T4 (EXP-001 baselines); Modal T4 (G1, G2, EXP-004 to EXP-008). Same code path; G1 was also verified under the parent's evaluation code.

## Methods
- B1 sector sweep; B2 greedy and radio-aware greedy; B3 (transit, lookahead, miss-likelihood): scripted references.
- **Terminology for B3:** they are *CEM-tuned waypoint policies*: scripted, belief-driven local-search rules whose six parameters were tuned offline with the cross-entropy method (baselines/cem_policies.py), used for inference only. They are not online planners. In the paper call them "CEM-tuned scripted policies" (short: "CEM policies"), never "CEM planners".
- B4 vanilla MAPPO; B5 IPPO (local critic); B6 MAPPO + entropy-potential shaping (Φ = −H(b*), coefficient 1, untuned); B7 MAPPO + COMA-style per-agent counterfactual baseline (D-006: λ-return minus the policy-weighted Q).
- **G1 (ours):**
  - reward `r̃_t = q_t − c`, where `q_t = Σ_p w*_p [1 − Π_{i∈S_t}(1 − P_d 1[‖x_p − z_i‖ ≤ R])]`, from the global weights before the step's miss update (product formula; q = 0 on crash steps);
  - discount `γ(1 − q_t)`;
  - training rollouts do not stop on a real detection;
  - PPO terms weighted by the survival probability `s_t = Π_{k<t}(1 − q_k)`, normalised to mean 1 (D-011);
  - same objective in expectation (the Rao-Blackwellization argument, guide §8 "Why it is unbiased").
- **G2 (ours; finished, inconclusive):**
  - `D_i = q_t − q_t^{−i}` (q without drone i's scan);
  - per-drone reward `r_i = w_T r̃_t + w_I D_i`, w_T = 1, w_I ∈ {0.5, 1.0};
  - critic V(s, i) with a one-hot drone ID (D-015);
  - selection rule pre-registered in EXP-003.

## Evaluation protocol
- Validation split: missions 20,000,000–20,000,999; every mission is replayed under all 5 radio conditions (crossed design). The test splits are reserved and unused.
- Checkpoint: final.pt. Sampled actions are primary, mode actions secondary (D-004).
- Primary metric: capped time to first detection (misses count as 50 s), lower is better. Secondary metrics: detection rate, crash, duplicate-scan rate, coverage.
- Statistics: two-level bootstrap (resample seeds, then missions as clusters, 10,000 resamples). A gain claim needs the 95% interval on the improving side **and** all seeds agreeing (4/4 for 4 seeds: ceil(0.8 n)).

## Results: baselines (EXP-001, validation, sampled, seeds 0–3, mean ± SD)
| method | capped time (s) | detection |
|---|---|---|
| B4 MAPPO | 22.37 ± 1.31 | 0.749 ± 0.025 |
| B5 IPPO | 22.55 ± 0.42 | 0.734 ± 0.015 |
| B6 shaping | 23.10 ± 0.78 | 0.735 ± 0.013 |
| B7 COMA-style | 22.20 ± 0.84 | 0.748 ± 0.023 |
| B1 sweep | 27.59 | 0.811 |
| B2 greedy | 21.72 | 0.780 |
| B2 radio-aware greedy | 21.81 | 0.772 |
| B3 CEM transit | 14.07 | 0.953 |
| B3 CEM lookahead | 14.01 | 0.949 |
| B3 CEM miss-likelihood | 14.93 | 0.950 |
- No difference vs B4 is detected for B5–B7. The intervals allow differences up to about 1.6 s (B5), 2.3 s (B6) and 1.6 s (B7).
- B4 is not converged at 2e6: its training capped time is still falling, with a slope of −2.3 to −3.5 s per 100 updates (results/exp001/learning_curves.md).
- Mode actions are 1–3 s worse than sampled for every learned baseline.
- Radio off costs B4 about 0.5 s; the scripted policies change by −0.3 to +1.0 s (exploratory).
- PPO diagnostics: KL 0.0052–0.0064, clip fraction 0.064–0.083, no entropy collapse.

## Results: G1 (EXP-002, validation, sampled, seeds 0–3)
- **G1 13.05 ± 0.11 s, detection 0.957 ± 0.003, crash 0.000, duplicate rate 0.033** (B4: 0.193).
- G1 − B4: capped time **−9.33 s [−10.52, −7.93], 4/4**; detection **+0.208 [0.180, 0.234], 4/4**. Gain claim on both.
- Mode actions: G1 13.13 ± 0.12 vs B4 24.74 ± 2.12, −11.61 [−13.31, −9.47], 4/4.
- Compute-matched (exploratory): the G1 snapshot at update 70 (1.79e6 simulated steps, fewer than B4's 2.0e6; 70 updates vs 148–157) scores 14.27 ± 0.38 s, detection 0.932, and −8.10 [−9.33, −6.71] vs B4, 4/4.
- G1 used 247–250 updates and 6.3e6 simulated steps (2.0e6 survival-weighted), 44 min per run on a T4.
- Learning speed: G1 reaches B1's detection rate (0.811, 10-update moving average of training rollouts) after 25–29 updates (0.64–0.74e6 simulated steps). B4 never reaches it.
- G1's learning curve has plateaued: its last-50-update slope is −0.24 to +0.33 s per 100 updates.
- G1 vs CEM (exploratory, mission-level bootstrap): −0.96 s [−1.53, −0.40] vs lookahead; −1.03 [−1.65, −0.41] vs transit; −1.88 [−2.55, −1.21] vs miss-likelihood.
- Per radio: G1 12.86–13.05 s on the four links, 13.53 s with the radio off.
- Explained variance 0.99 (G1, of its own target) vs about 0.5 (B4). These are different targets, so the two are not like-for-like.
- The gradient-variance proxy has not been measured yet; "lower gradient variance" is a hypothesis.
- QA: Gate 4 PASS WITH NOTES (attempt 2); G1 PASS WITH NOTES (attempt 2). No leakage was found.

## Results: G2 (EXP-003, validation, sampled, seeds 0–3): **inconclusive** (no detectable gain; QA PASS WITH NOTES). Do not call it a "null result".
- G1 (parent) 13.05 ± 0.11 s, detection 0.957 ± 0.003, duplicate rate 0.033, coverage 22.3.
- G2 w_I = 0.5: 12.96 ± 0.18 s, detection 0.958 ± 0.005, duplicate 0.038, coverage 21.7. G2 − G1 = −0.09 s [−0.63, 0.45], 3/4 seeds; detection +0.001 [−0.007, 0.009], 2/4.
- G2 w_I = 1.0: 13.37 ± 0.28 s, detection 0.954 ± 0.003, duplicate 0.050, coverage 21.8. G2 − G1 = +0.32 s [−0.26, 0.91], 0/4 seeds; detection −0.003 [−0.010, 0.005], 1/4.
- Mode actions: G1 13.13 ± 0.12; w_I = 0.5 13.10 ± 0.11 (−0.04 [−0.56, 0.48], 3/4); w_I = 1.0 13.34 ± 0.09 (+0.21 [−0.36, 0.76], 0/4).
- No gain claim. The duplicate-scan rate rose with w_I, opposite to the hypothesis; crash 0 for all.
- Learning speed (training rollouts): reaches B1's detection after 21–25 updates (w_I = 0.5) and 23–27 (w_I = 1.0) vs 25–29 for G1. Training capped time at update 25: 18.4–19.7 s vs 20.3–21.5 s. Final training levels are similar.
- 251–259 updates; PPO diagnostics: KL 0.0042–0.0047, clip fraction 0.051–0.059, no gate failures.
- Interpretation: G1's expected-detection reward already discourages redundant scans (a redundant scan adds little to q_t), so little blind-credit inefficiency is left on the standard task. Decision (D-017): G2 is not stacked; it stays recorded as inconclusive (recorded, not stacked). Next increments are prioritised by evidence (hard task first; communication credit only if the radio matters there). Treat this as a finding, not a failure.

## Prior work pointers
docs/notes/literature-review-2022-2026.md (domain and per-gap related work), docs/PRIOR_RESULTS.md (older repository).

## Contribution framing (honest)
- **Direct prior for G1 (must be cited): Manjanna, van Hoof & Dudek, IEEE SSRR 2018 (`manjanna2018adaptive`)** replaced a sparse "target found" reward with the searched probability mass and argued the expected objective is unchanged (single robot, perfect detection, static target, plain policy gradient). Do not call the expected-detection reward or its unbiasedness argument new; say "to our knowledge" for the specific combination.
- Neither idea is new as a concept. Expected rewards under a belief are standard in POMDPs. Difference rewards go back to Wolpert & Tumer and Agogino & Tumer.
- Our contribution:
  1. exact, posterior-based versions inside MAPPO for multi-drone search under lossy communication;
  2. a controlled, pre-registered comparison (same code; flag-off bit-identity) showing G1's large effect;
  3. the finding that learned MAPPO baselines sit at greedy level while G1 reaches CEM level.
- QA wording for G2: the redundant-scan explanation is untested. The teammate-duplicate rate rose, but re-scans of recently scanned cells halved (0.153 → 0.08).

## Results: hard task (EXP-004, validation, sampled, seeds 0–3; QA PASS WITH NOTES)
| method | capped time (s) | detection |
|---|---|---|
| B4 MAPPO | 36.37 ± 0.26 | 0.422 ± 0.008 |
| B5 IPPO | 36.70 ± 0.39 | 0.419 |
| B6 entropy shaping | 36.78 ± 1.04 | 0.421 |
| B7 COMA baseline | 36.85 ± 0.78 | 0.415 |
| **G1 expected-detection** | **26.33 ± 0.28** | **0.730 ± 0.005** |
| B1 Sweep | 36.27 | 0.516 |
| B2 Greedy / B2r | 33.59 / 33.76 | 0.509 / 0.500 |
| B3 CEM-tuned (transit / lookahead / miss-lik.) | 26.44 / 26.84 / 26.43 | 0.753 / 0.732 / 0.746 |
- G1 − B4 = **−10.05 s [−10.98, −9.11], 4/4**; detection +0.307 [0.285, 0.330], 4/4. The claim holds.
- B5–B7 vs B4: no difference detected.
- B4 does not beat Sweep: B4 − Sweep = +0.10 s [−1.02, 1.19]; Sweep detects more (0.516 vs 0.422). B4 is not broken (same code). "Undertrained and noise-limited" is a **hypothesis**: 101–103 updates at 2e6 on the hard task, the curve still falling, critic EV 0.18–0.21.
- G1 vs B3 CEM-tuned: **indistinguishable in capped time** (intervals about ±1 s); G1's detection is slightly below B3 transit (−0.024 [−0.046, −0.001]).
- Communication (radio off − reliable): B3 −0.13 / +0.15 / −0.06 s (all intervals include 0) → cannot be shown to matter by the guide's criterion. G1 +0.48 s [−0.18, 1.13] (**weak, not absent**). Radio-aware Greedy +1.15 [0.69, 1.63].

## Results: B4 at 5e6 steps and B6/B7 seed 4 (EXP-005; QA PASS WITH NOTES; **one seed**, descriptive)
- B4 seed 0 at 5e6: 20.22 s / 0.805 (sampled), 20.09 s (mode), against 22.79 s / 0.735 at 2e6 (same seed). The curve levels off (slope +0.81 s per 100 updates), still about 7 s behind G1 (13.05). Caveat: the schedules are tied to the budget, so this is a different run, not a continuation.
- 5-seed means: B6 23.02 ± 0.70 s, B7 22.70 ± 1.34 s (sampled).

## Results: G1-T time-aligned objective (EXP-008; QA PASS WITH NOTES) **new best method**
- G1-T = G1 with the training objective aligned to the metric: a per-step time cost c = 0.01 while the target is unfound, **γ = 1**, the same survival discount (1 − q_t), survival-weighted losses and budget. The expected return = −c × expected capped steps (an exact identity, tested).
- Standard task, validation, sampled, seeds 0–3: **G1-T 12.56 ± 0.23 s, detection 0.954 ± 0.003** vs G1 13.05 ± 0.11 / 0.957.
- **G1-T − G1 = −0.48 s [−0.89, −0.07], 4/4 → gain claim.** Detection −0.003 [−0.010, 0.004] (no change). Mode actions: −0.59 s [−1.02, −0.15], 4/4.
- Duplicate rate 0.028; coverage 21.1. 245–257 updates.
- By target distance from the report (mission-level, descriptive): 0–4 m −0.06 [−0.52, +0.41]; **4–8 m −0.80 [−1.24, −0.37]; 8–12 m −0.74 [−1.24, −0.22]**; ≥ 12 m +0.27 [−0.66, +1.25], with far-target detection **−0.029 [−0.048, −0.009]** (a possible cost).
- The pre-registered mechanism (helping far targets) is **not supported**; the gain is mid-range. **Attribution: see EXP-010 below** (the time-cost reward alone reproduces the gain at 2e6 steps).
- The motivation (pre-registered): G1 lost most time on targets ≥ 12 m from the report (24.5 s, detection 0.824) and near edges (22.5 s); misses cost 2.14 of its 13.05 s.

## Results: G1-T ablation (EXP-010; QA PASS WITH NOTES), standard task, seeds 0–3, sampled
- Arm A "γ = 1 only" (G1 reward q − c, γ = 1): 14.05 ± 0.24 s. Arm B "time cost only" (reward −c, γ = 0.995): 12.51 ± 0.16 s. (G1 13.05, G1-T 12.56.)
- **B − G1 = −0.54 s [−0.94, −0.13], 4/4** (the time cost alone helps). **A − G1 = +1.01 s [+0.54, +1.49], 0/4** (γ = 1 alone was worse at 2e6 steps; arm A was still improving).
- B − G1-T = −0.06 s [−0.45, +0.34], 2/4: not detectably different — **not equivalence** (the interval is about the size of the whole gain). A − G1-T = +1.49 s [+0.97, +2.01], 0/4. Mode actions agree.
- Required wording: "At 2e6 steps, the per-step time-cost reward alone reproduces G1-T's gain; the extra effect of γ = 1 on top of it (+0.06 s [−0.34, +0.45]) is not detected; γ = 1 alone was worse." γ = 1 is what makes G1-T's expected return exactly the metric.
- Detection unchanged in every contrast. B's distance profile mirrors G1-T's (4–12 m gains).

## Results: G1-T on the hard task (EXP-009; QA PASS WITH NOTES), seeds 0–3, sampled
- G1-T hard 26.71 ± 0.45 s, detection 0.689 ± 0.011, vs G1 hard 26.33 ± 0.28 s / 0.730 (EXP-004 runs, golden parent 158a0e3).
- **G1-T hard − G1 hard = +0.38 s [−0.43, +1.21], 1/4 → inconclusive**: "not shown to transfer at 2e6 steps". Detection −0.040 [−0.060, −0.022] (0/4). Mode +0.18 [−0.60, +0.92].
- Post hoc, mission-level (ignores seed variance): targets ≥ 12 m from the report (38% of hard missions) +1.25 s [+0.49, +2.00], detection −0.062.
- Caveats that must travel with any statement: neither method converged (G1-T slopes −0.7 to −4.0 s per 100 updates, final entropy 0.75–0.80 vs G1 0.56–0.62); G1-T clip fraction 0.039–0.047 (just below the 0.05 band).
- G1 stays the reference on the hard task; G1-T stays the best method on the standard task.

## Results: model mismatch (EXP-006; QA PASS WITH NOTES, attempt 2), evaluation only
- Trained policies are evaluated in worlds where only the TRUE parameters change; every belief, policy and reward model still assumes the standard model. The CEM policies use the assumed radius.
| true world differs by | G1 (4 seeds) | best B3 | G1 − best B3, mission [95%] | non-inferior (≤ +1.0 s margin) |
|---|---|---|---|---|
| detection 0.60 (assumed 0.75) | 15.15 ± 0.32 s, det 0.932 | lookahead 15.56 | −0.41 [−1.09, +0.28] | yes |
| scan radius 3.0 m (assumed 3.4) | 15.88 ± 0.23 s, det 0.924 | transit 16.41 | −0.53 [−1.31, +0.23] | yes |
| report noise 9 m (assumed 6.8) | 17.94 ± 0.18 s, det 0.887 | transit 18.52 | −0.58 [−1.24, +0.04] | yes |
| drift 2× (beyond the prior box) | 13.21 ± 0.34 s, det 0.956 | transit 14.17 | −0.96 [−1.60, −0.33] | yes, and better |
- Wording: **G1 is non-inferior to the best CEM-tuned scripted policy (1.0 s margin) in all four variants, and better only under 2× drift.** Its nominal ~1 s edge shrinks to 0.4–0.6 s under the detection, radius and noise mismatches. Never write "never worse" or "advantage survives".
- G1 degradation from nominal: +2.1, +2.8, +4.9, +0.2 s, comparable to the scripted policies; report noise hurts Greedy most (+6.9 s). B4 at 5e6 (one seed) stays about 7–8 s behind G1.
- Caveats: evaluation only; one mismatch at a time; no false-alarm model; radio not mismatched; "best B3" chosen on the same data (conservative for G1).

## Results: private-reports variant (EXP-007; QA PASS WITH NOTES), scripted only
- Variant: each drone gets its own independent noisy report (σ 6.8 m), shareable only over the existing lossy radio (one extra record type); there is no public report. Everything else is the standard task. Beliefs apply received reports as exact likelihood factors; the global belief uses all three.
- Pre-registered gate (radio off − reliable, best B3 by reliable = lookahead): **+5.07 s [+4.08, +6.06]**; transit +4.48, miss-likelihood +4.06, Radio-aware Greedy +3.73; Sweep and Greedy 0 (they do not use the radio). Lossy radios cost ≤ about 0.4 s against reliable.
- **Caveat (must be stated):** +5.07 s is the radio-off penalty of the adapted scripted policies, **not the value of communication**. With sectors fixed at the box centre (QA diagnostic), the penalty is +1.26 [−0.00, +2.53] s (lookahead) and +1.59 [+0.18, +3.08] s (transit), so the information value is about 1.3–1.6 s; the rest is a coordination artefact.
- Status: test bed established; learned methods and G3 not yet run on it (future work).

