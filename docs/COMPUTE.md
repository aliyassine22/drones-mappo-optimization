# Compute plan

**Agreed budget (user, 2026-11-24): $7 on Modal.** Any plan that would exceed it stops for the user (workflow rule). Modal sign-in is done by the user; no token is stored in this repository or handled by the agent.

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
| 2026-11-24 | Sign-in smoke test: one CPU container (0.125 core, 128 MiB, under a minute, no project files uploaded) | under 0.01 | not read from billing | about 7.00 |
