# Credit-aware MAPPO for cooperative multi-drone search

Three drones search a 42 × 42 m area for a drifting target. Each drone flies or scans; a scan finds the target with probability 0.75 when it is within range. The drones start from a noisy reported position and share scan records over a lossy radio. Each drone keeps a particle-filter belief of where the target can be. The question is how to make standard multi-agent PPO (MAPPO) learn to search well.

**Main finding.** At 2 × 10⁶ steps, the learned MAPPO baselines are at the level of a greedy heuristic (B4 is not converged). Their reward (+1 only when a scan happens to detect) is mostly luck; the hypothesised mechanism is that this adds variance (not measured). Replacing that reward with the **expected detection probability under the belief** (G1), and then aligning the training objective with the evaluation metric (G1-T), gives learned policies comparable to or slightly better than the CEM-tuned scripted policies (exploratory comparison).

## Results (validation split, 2×10⁶ joint steps, 1000 missions × 5 radio conditions, 4 seeds)
Capped time = seconds to first detection, with misses counted as 50 s (lower is better).

| method | standard task | hard task | detection (standard) |
|---|---|---|---|
| B1 Sweep (scripted) | 27.59 s | 36.27 s | 0.811 |
| B2 Greedy (scripted) | 21.72 s | 33.59 s | 0.780 |
| B3 CEM-tuned scripted, best | 14.01 s | 26.43 s | 0.949 |
| B4 MAPPO | 22.37 s | 36.37 s | 0.749 |
| B5–B7 (IPPO, entropy shaping, COMA baseline) | 22.20–23.10 s | 36.70–36.85 s | 0.734–0.748 |
| **G1 Expected-Detection Reward** | **13.05 s** | **26.33 s** | **0.957** |
| G2 Per-Drone Credit (inconclusive, not used) | 12.96–13.37 s | – | 0.954–0.958 |
| **G1-T Time-Aligned Objective (best)** | **12.56 s** | 26.71 s (not shown to beat G1) | 0.954 |

- G1 − B4: −9.33 s [−10.52, −7.93] (standard) and −10.05 s [−10.98, −9.11] (hard), all 4 seeds agreeing. An exploratory compute-matched check and a 5 × 10⁶-step MAPPO run (one seed) suggest the gain is not just extra training.
- G1-T − G1: −0.48 s [−0.89, −0.07], 4/4.
- **Ablation (EXP-010):** at 2e6 steps, the per-step time cost alone reproduces this gain (−0.54 s [−0.94, −0.13] vs G1, 4/4). The extra effect of γ = 1 on top of it is not detected (+0.06 s [−0.34, +0.45]). γ = 1 alone was worse (+1.01 s, 0/4).
- **Hard task (EXP-009):** G1-T was not shown to transfer (+0.38 s [−0.43, +1.21] vs G1, 1/4, inconclusive). It finds fewer far targets, and neither method had converged. G1 stays the hard-task reference.
- **Model mismatch:** G1 is non-inferior to the best scripted policy when the true detection probability, scan radius, report noise or drift differs from the model.
- **Communication:** on the standard and hard tasks, silencing the radio barely matters. In the "private reports" variant (each drone has its own report, shareable only by radio) it does: about 1.3–1.6 s of information value. This variant is the test bed for communication credit (G3).

Full records: `experiments/EXP-*.md`. Code names and their meanings: [docs/NAMES.md](docs/NAMES.md).

## Method in one paragraph
- **G1:** reward `q_t − c`, where `q_t` is the probability (product formula, exact particle posterior) that this step's scans detect the target. Discount `γ(1 − q_t)`. Training rollouts do not stop on a lucky detection. PPO losses are weighted by the survival probability.
- **G1-T:** a per-step time cost with γ = 1, so the expected return equals −c × the expected capped time. The ablation credits the measured gain to the time cost.

Both keep the objective the same in expectation (a Rao–Blackwellization of the detection coin flip); removing most of its variance is the hypothesised mechanism (not measured).

## Repository layout
| path | content |
|---|---|
| `sim/` | vectorised environment, quadrotor flight model, lossy radio, task variants (standard, hard, model-mismatch, private reports); team size (`sim/team.py`, default 3) |
| `belief/` | particle-filter beliefs (global and per drone), rendering to network inputs |
| `baselines/` | scripted references B1–B3 |
| `algos/` | MAPPO trainer, critics, G1/G1-T/G2 terms, size-free networks for scalable teams (`algos/scalable.py`); each behind a config flag, off by default |
| `eval/` | evaluation splits, crossed radio evaluation, two-level bootstrap, comparison tool with provenance checks |
| `experiments/` | pre-registered experiment records (EXP-000 to EXP-011) and analysis scripts |
| `results/` | generated comparison tables, summaries and raw-file hashes |
| `configs/` | YAML configs per method |
| `cloud/modal_runs.py` | runs training and evaluation on Modal GPUs at a pinned commit |
| `paper/` | IEEE paper draft (LaTeX), figures (SVG sources plus PDF), facts sheet, bibliography |
| `docs/` | implementation guide, status, decisions, open questions, QA reports; scalable-teams plan (`docs/SCALABLE_TEAMS_PLAN.md`) |
| `tests/` | about 300 tests, including golden fingerprints that prove each flag-off path reproduces its parent bit for bit |

## How to run
```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
python -m pytest -q                                   # full test suite
python -m algos.train --config configs/g1_expected_detection.yaml --seed 0 --out runs/g1/seed0
python -m eval.rl_eval runs/g1/seed0 --split validation --actions sampled
python -m eval.compare --root <dir> --methods b4 g1 --seeds 0 1 2 3 --baseline b4 --actions sampled --scripted <dir>/scripted --out <out>
modal run cloud/modal_runs.py --exp exp_name --runs g1t:0,g1t:1          # cloud (one app per batch)
python -m eval.rl_eval runs/g1t_noid/seed0 --split validation --actions sampled --drones 5   # other team size
cd paper && tectonic -X compile main.tex                                  # paper PDF
```

## Research process
- Each increment is pre-registered (hypothesis, claim rule, decision rule) before any run.
- Each increment is implemented behind a flag and tested, including mutation tests.
- Each increment is reviewed by an independent QA pass before the next one builds on it.
- A gain is claimed only when the 95% two-level bootstrap interval lies on the improving side **and** all seeds agree.
- The test splits are reserved for one final evaluation.
