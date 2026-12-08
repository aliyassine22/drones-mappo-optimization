# Compute plan

**Agreed budget: $30 of new Modal credit for the scalable stages (D-024, 2026-12-05).** Earlier phases: $25 (D-013, 2026-11-28; first recorded as $7). Any plan that would exceed it stops for the user (workflow rule). Modal sign-in is done by the user; no token is stored in this repository or handled by the agent.

## Prices
From modal.com/pricing, read by a reading agent on 2026-11-24 (per second; the page showed no separate hourly figures, so the hourly values are computed here). The page lists $30 per month of free credits for the Starter plan; whether they apply to this account, and whether a card is required, was not established. "Non-preemptible" sandboxes cost 3x.

| GPU | GPU only, $/h | With 4 CPU cores and 16 GiB, $/h | Hours for $7 |
|---|---|---|---|
| T4 | 0.59 | 0.91 | 7.7 |
| L4 | 0.80 | 1.12 | 6.3 |
| A10 | 1.10 | 1.42 | 4.9 |
| A100 40 GB | 2.10 | 2.42 | 2.9 |
| H100 | 3.95 | 4.27 | 1.6 |

CPU core $0.0000131/s and memory $0.00000222/GiB/s are billed on top of the GPU.

## Local measurements (RTX 3050 Ti Laptop, 4 GiB, 16 logical CPUs)
- Simulator (fast physics, 256 missions, random actions): 25,600 mission-steps in 0.91 s (about 28,000 per second), 85% of it in the flight model, which runs on the CPU. One measurement while QA was also running.
- Actor-sized network (3 conv layers of 32 channels on 14 x 14, MLP 128): one forward and backward pass over 76,800 observations takes about 1.0 s (chunks of 8,192, 1.2 GiB peak).
- A batch of 256 missions x 100 steps is 25,600 mission-steps, so the 2e6-step budget is about 78 updates per run.

## Reading
The simulator is CPU-bound and the network is small, so a large GPU would sit mostly idle. Use T4 or L4, or the local GPU, unless a pilot shows otherwise. Not yet measured: belief updates (not built), rollout inference, and any Modal run. So there is no total estimate yet. The guide needs about 40 baseline training runs (4 methods x 5 seeds x 2 task variants) before Phase 5, plus one 5e6-step run.

## Rules until the budget is settled
1. Pilot locally first (1 seed). Use the measured seconds per update to compute the Modal cost before launching.
2. Launch on Modal only when the projected cost of that batch is below the remaining budget. Log the cost of every batch here.
3. Do not exceed $7 in total; ask the user before a batch that would.
4. Keep jobs resumable (checkpoint every few updates): preemptible containers can be stopped.

| Date | Batch | Projected $ | Actual $ | Remaining $ |
|---|---|---|---|---|
| 2026-11-24 | T4 benchmark, 3 B4 updates (27.6 s in the container) | 0.01 | not read from billing | about 6.98 |
| 2026-11-24 | Sign-in smoke test: one CPU container (0.125 core, 128 MiB, under a minute, no project files uploaded) | under 0.01 | not read from billing | about 7.00 |


## Measured on 2026-11-24 (B4, default settings, 256 missions, about 22,000 samples per update)

| Machine | Rollout s | Update s | Total s per update | 145 updates (2e6 steps) | Cost per run |
|---|---|---|---|---|---|
| Laptop RTX 3050 Ti | 3.0 | 5.1 | 8.1 | 16 to 20 min | 0 |
| Modal T4, 4 cores, 8 GiB | 2.8 to 4.2 | 5.7 to 6.2 | 8.6 | about 21 min | about $0.29 |

- The T4 is no faster than the laptop. The rollout is CPU-bound and the update is GPU-bound. Cost uses $0.000234 per second (T4 $0.000164, 4 cores $0.0000524, 8 GiB $0.0000178).
- An L4 benchmark was attempted once: no container started within about 9 minutes, cause unknown, no logs. The L4 price is $0.000292 per second with the same cores and memory; its speed on this workload is not measured.
- Projection on T4: 40 baseline runs (4 methods x 5 seeds x 2 variants) at $0.29 = about $11.6, plus the 5e6-step run (about $0.7). That exceeds the $7 budget. B7 (COMA) updates cost about 50% more than B4 (9.9 s against 6.5 s on the laptop), and a setting with 10 epochs would roughly double the update part.
- The laptop is free: about 11 to 14 hours for the same 40 runs, sequential.
- Not measured: several runs sharing one GPU, other GPU types, the $30 monthly free credits.
| 2026-11-28 | Old-account EXP-001 relaunch, stopped (3 updates) | - | about 0.03 | - |
| 2026-11-28 | G1 pilot (2 attempts) + full G1 seeds 0-3 + u0070 snapshot evals (new account) | 2.2 | about 2.55 | about 22.45 of 25 |
| 2026-12-04 | EXP-009 G1-T hard, seeds 0-3 (Modal T4, 24 min wall) | 2.5 | about 1.30 (runner estimate) | user reported $30 of credit before these runs |
| 2026-12-04 | EXP-010 ablation, 8 runs (Modal T4, 45 min wall) | 5.0 | about 4.85 (runner estimate) | about 23.85 of the reported 30 |
| 2026-12-05 | New credit for the scalable stages (D-024) | - | - | 30.00 |
| 2026-12-05 | EXP-011 g1t_noid, seeds 0-3 + 3-drone eval (Modal T4, 45 min wall) | 2.9 | about 2.49 (runner estimate) | about 27.5 left |
| 2026-12-05 | EXP-011 transfer evals 2/4/5/6 drones + scripted at those sizes (T4 + CPU, 14.5 min wall) | under 1 | about 0.6-0.8 (estimate: up to 4 T4 in parallel) | about 26.8 left |
| 2026-12-06 | EXP-011 re-trained parents g1t, g1, seeds 0-3 (Modal T4, 93 min wall) | 5.9 | about 5.09 (runner estimate) | about 21.7 left |
| 2026-12-06 | EXP-011 3-drone scripted references (Modal CPU) | - | under 0.3 | about 21.4 left (EXP-011 total about 8.6) |
| 2026-12-06 | EXP-012 pilots: g1t_sf 42 m + scratch at 48/54/60 m, 10 updates each (Modal T4) | 0.2 | about 0.28 (runner estimate) | about 21.1 left |
| 2026-12-06 | EXP-012 S: g1t_sf seeds 0-3, 3 drones / 42 m, with evaluation (Modal T4, 51.5 min wall) | 3.2 | about 2.33 (runner estimate) | about 18.8 left |
| 2026-12-06 | EXP-012 F first batch (48/54 m completed; 60 m interrupted by a lost connection) | 3.6 | about 3.0-3.2 (214 container-minutes, QA estimate) | about 15.7 left |
| 2026-12-06 | EXP-012 F 60 m relaunch (Modal T4, 49.6 min wall) | 3.1 | about 2.61 (runner estimate) | about 13.1 left |
| 2026-12-06 | EXP-012 Z evaluations + scripted references at 48/54/60 m (T4 + CPU, 14.8 min wall) | under 1 | about 0.5-0.8 (estimate) | about 12.4 left (EXP-012 total about 9) |
| 2026-12-06 | EXP-014 B4 pilots: b4_sf at 48/54/60 m, seed 900, 10 updates each (Modal T4) | 0.2 | about 0.19 (runner estimate) | about 12.2 left |
| 2026-12-06 | EXP-014 CEM tuning + validation evaluation (local CPU) | - | 0 | about 12.2 left |
| 2026-12-07 | EXP-014 B4 seeds 0-3 at 48/54/60 m with evaluation (Modal T4, 154 min wall) | 9.5 | about 8.47 (runner estimate) | about 3.7 left (EXP-014 total about 8.7) |
| 2026-12-07 | EXP-015 test_fast evaluations, 84 (local laptop GPU/CPU) | - | 0 | about 3.7 left |
- Batches between 2026-11-29 and 2026-12-01 (EXP-003 to EXP-008) are costed in their EXP records.
| 2026-12-06 | EXP-017 G3 on the private variant: 12 runs + scripted (Modal T4, 270 min wall) | 8-10 (revised to 14-17 during the run) | about 13.88 (runner estimate) | about 37.7 of the reported 30 + the 10 approved for G3 |
