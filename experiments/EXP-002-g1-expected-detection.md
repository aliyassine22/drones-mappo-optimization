# EXP-002: G1 expected-detection reward and survival discount (Phase 5, increment G1)

- Date / author / git commit: 2026-11-28, implementation agent; commit recorded in every run's `manifest.json`
- Increment: G1. Parent: B4 (vanilla MAPPO, setting E), EXP-001.
- Written **before** any G1 code or run. Changes after the first result are listed under "Deviations".

## Hypothesis
Replacing the sampled detection reward with its expectation under the exact global posterior, `q_t`, and discounting by `γ(1 − q_t)` (guide 8, G1) reduces the variance of the policy gradient and improves the policy B4 reaches at the same budget, without changing the optimal policy.

## Change (one research change, flag `reward.expected_detection`, default off)
- Reward `r̃_t = q_t − c` on running steps (c = 0.001). On a crash step, `q_t = 0` and `r̃_t = −c − 1`.
  - `q_t = Σ_p w*_p [1 − Π_{i∈S_t}(1 − P_d · 1[‖x_p(t) − z_i‖ ≤ R])]`, using global weights before the step's miss update (product formula).
- Discount `γ̃_t = γ(1 − q_t)`. In GAE, `γ(1 − done_t)` becomes `γ̃_t (1 − crash_or_timeout_t)`.
- Training rollouts do not end on a real detection: they run until crash or step 100, and the belief treats every scan as a miss. **Evaluation is unchanged** (real detection, real termination).
- **D-011 (user):** the PPO policy, value and entropy terms of step t are weighted by the survival probability `s_t = Π_{k<t}(1 − q_k)`, normalised to mean 1 over the rollout. Advantage normalisation uses the same weights. This keeps B4's state distribution, so G1 tests only the reward-noise reduction.
- **D-012 (user):** the 2e6-step budget counts survival-weighted steps `Σ s_t`. Actual simulated steps are logged.
- Training-rollout statistics (log only): `found` and `time_s` from the first real detection; `return` = mean survival-weighted sum of `r̃`.

## Fixed setup (same as the parent)
Setting E, `configs/base.yaml`; standard task; training radios uniform; seeds 0, 1, 2, 3 (D-010); evaluation per EXP-001: validation split (1000 missions × 5 radios), `final.pt`, sampled actions primary, mode secondary. Parent numbers: B4 runs of EXP-001 (commit b3bd823). G1 code must reproduce B4 bit for bit with the flag off (regression test), which is what allows comparing with runs from the earlier commit.

## Tests written before training
1. Flag off: a short B4 training run (CPU) gives bit-identical weights and log rows to commit b3bd823 (golden values).
2. `q_t` is 0 when nobody scans, lies in [0, 1] and is monotone in the number of non-overlapping scans. Overlapping scans give `1 − 0.25²` for a particle inside both footprints.
3. Calibration in a G1 rollout: before the first real detection, the mean realised detection indicator equals the mean `q_t` (binomial 95% interval).
4. GAE matches a hand-computed 5-step example with given `q_t`. The product of `γ̃` equals `γ^t s_t`.
5. Environment: `terminate_on_detection=False` keeps missions running after detection, keeps the first detection time, and leaves the default behaviour unchanged.
6. Survival weights: `s_0 = 1`, `s_t = Π_{k<t}(1 − q_k)`, and with `q = 0` everywhere the weighted losses equal the unweighted ones. Budget accounting is survival-weighted.

## Pilot
1 seed (900), about 10 updates, local or Modal. Check PPO diagnostics (KL, clip fraction, entropy, explained variance), the value scale and `q_t` statistics. The pilot is not part of the result.

## Metrics, statistics and decision rule (pre-registered)
- Primary: capped time (validation, sampled), G1 − B4, two-level bootstrap (10,000 resamples). Gain claim: the 95% interval lies below zero **and** 4 of 4 seeds agree (D-008/D-010). Secondary: detection, crash, mode actions, per radio (exploratory).
- Guide 8 measures, reported descriptively:
  - learning speed: training steps until the training-rollout detection rate first reaches B1's validation detection (0.811), as a 10-update moving average;
  - gradient-variance proxy (`experiments/grad_variance.py`): spread of the policy-gradient estimate across 8 independent rollout batches of 64 training missions at fixed weights, at `final.pt` of every G1 and B4 run (snapshots hold only the actor, so earlier points cannot be measured; changed before any run). Reported: trace of the covariance, squared mean norm, and their ratio.
- All claims are stated "at 2e6 joint steps" (B4 is not converged there, EXP-001).
- **Decision:** keep G1 if the primary claim holds. If no claim but the direction is favourable (G1 mean better, ≥ 3 of 4 seeds) and there is no regression in detection or crash, **keep provisionally** and say so. If G1 is worse (interval above zero), **drop**. Otherwise inconclusive: report, and ask the user before stacking G2 on it.

## What would count against the setup
- KL ≥ 0.03, NaNs, entropy below 0.1 before half of training: investigate before reporting.
- The flag-off regression test failing: no G1 result is reported.

## Pilot (not part of the result)
Modal T4, commit f073a1e, seed 900, 10 updates (1.7 min, about $0.02). A first attempt at ffe9a87 crashed at the first log line: `algos/train.py` printed the now-float step count with an integer format. Fixed in f073a1e, with a G1 train-CLI test.
- PPO diagnostics: approx-KL 0.004–0.008, clip fraction 0.017–0.094 (in band from update 3), entropy 2.19 → 1.91 (smooth), explained variance 0.46 → 0.89.
- Budget accounting: about 22,400 survival-weighted steps in update 1, falling to about 13,450 by update 10 as detections become likely, against about 25,000 simulated. The run will have a similar number of updates to B4 (D-012).
- Time per update: 2.6 s rollout + 6.6 s update on T4.
- Training-rollout detection rose from 0.22 to 0.73 in 10 updates. Descriptive only, on a non-reporting seed.

## Results
(to be filled)

## Deviations
(none yet)

## Interpretation / Decision / QA
(to be filled)
