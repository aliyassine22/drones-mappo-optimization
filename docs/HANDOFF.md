# Handoff note (2026-11-25)

For a collaborator and their agent continuing this project. It summarizes decisions made in the working chat; the records it links to are the authority. If they disagree, trust the records and say so.

## First message to give your agent
> Read CLAUDE.md, docs/HANDOFF.md, docs/STATUS.md, docs/IMPLEMENTATION_GUIDE.md, docs/OPEN_QUESTIONS.md and experiments/EXP-000-b4-tuning.md. Follow .claude/skills/drone-marl-research-workflow/SKILL.md. Do not start any experiment. Tell me where the project stands and what decisions are open.

If the agent is not Claude Code, also point it at `.claude/skills/` and `.claude/agents/qa-reviewer.md` by path. The Modal skill is in `.agents/skills/modal` (CLAUDE.md says `.agent`; the folder is `.agents`) and must be read by path.

## Where we are
- Phases 0 to 3: PASS at their gates (docs/qa/).
- Phase 4 (baselines), branch `phase-4-baselines`: code, configs, tests and the tuning experiment EXP-000 are done. **No full baseline run has started. Gate 4 QA has not been run.**
- Increments G1 to G6 are not started; their flags raise NotImplementedError.
- Full test suite on 2026-11-25: 168 passed in 5 min 19 s.

## HOLD on experiments
On 2026-11-25 the project owner said to stop running experiments after EXP-000 seed 901, which has finished. The hold covers local and Modal runs. A collaborator's agent should not treat this note as permission to resume: the project owner lifts it.

## Open decisions (project owner)
1. **Training setting, B or E** (EXP-000). Sampled actions, mean capped time to first detection on 500 validation missions x 5 radios (lower is better):

   | ID | Change from default | Seed 900 | Seed 901 | Mode actions, 901 | Mean clip fraction, 900 / 901 |
   |---|---|---|---|---|---|
   | A | none | 24.40 s | 24.21 s | 43.74 s | 0.005 / 0.004 |
   | B | 4 minibatches | 22.51 s | 22.75 s | 34.06 s | 0.021 / 0.018 |
   | E | 4 minibatches, lr 1e-3 | 22.49 s | 21.56 s | 22.56 s | 0.087 / 0.081 |

   The rule fixed beforehand gives B, but it did not say how to separate B from D, and it left out Gate 4's clip-fraction range (0.05 to 0.3), which B misses and E meets on average. The agent recommended E. That changes the rule after seeing results, on two seeds without confidence intervals, and must be reported as such.
2. **Laptop or Modal** for the full baselines. Measured: RTX 3050 Ti 8.1 s per update, Modal T4 8.6 s. 40 runs (4 methods x 5 seeds x 2 variants) are about 11 to 14 h on the laptop or about $12 on a T4; the agreed Modal budget is $7 (docs/COMPUTE.md). These costs assume default settings. The agent recommended the laptop.
3. **OQ-15:** sampled or mode actions for evaluation. Decide on validation, before any test split is touched.
4. **OQ-13, OQ-14, OQ-16:** provisional choices not yet shown to the owner. Gate 0 notes on G1 survival weighting and G2's drone ID: needed before G1 and G2.

Accepted by the owner as provisional: OQ-8, OQ-10, OQ-11, OQ-12, OQ-17.

## Next steps once the hold is lifted
1. Record the B or E decision in EXP-000 and put the setting in `configs/base.yaml` (unchanged across B4 to B7 and later increments). **It is not in the configs yet; they still hold the defaults.**
2. Train B4 to B7: 5 seeds, at least 2e6 joint steps, standard and hard variants; one 5e6-step B4 run. Seeds 900 and 901 are pilot-only.
3. Evaluate B1 to B3 on both variants and all five radios. On the hard variant, check that `off` is clearly worse than `reliable` for B3, and record it if not.
4. Write experiments/EXP-baselines.md, mark `awaiting QA` in STATUS, run the qa-reviewer (guide 7.3, Gate 4).
5. Only then G1, G2, G3, G4, G5a, G5b, G6, one branch each.

## Things that are easy to get wrong
- Test splits (`eval/splits.py`) are used once, for frozen methods. Never tune or pick checkpoints on them; ask the owner before the first use.
- Actors see only their own belief, scans and received records. Each viewer resamples its own particles (OQ-10); sharing them leaks privileged information.
- Networks apply log1p(196 p) to belief channels (OQ-17). Without it, B4 ignored its belief.
- Keep `chunk` at 1024 on a 4 GiB GPU; 8192 paged memory and took about 110 s per update.
- `ENV_VERSION` is 1.0 and must not change after the baselines.
- Never edit QA reports, and never review your own work.
- The learned policies are still weaker than the scripted ones: on 200 validation missions (a different set from EXP-000) radio-aware greedy took 21.8 s and the two CEM search policies about 15 s.
- `cloud/modal_app.py` only has benchmarks; its docstring mentions a `train_batch` that does not exist. An L4 benchmark never started a container (cause unknown).

## Setup
1. Clone, and check out `phase-4-baselines`.
2. Get the data zip from the project owner and extract it in the project root. It adds `runs/` (checkpoints, logs and EXP-000 results) and `third_party/old-repo` (reference code at commit 3f66910). Both are git-ignored. `third_party/old-repo` is read-only. Without the zip, get the reference code with:
   ```
   git clone https://github.com/sleimanelhajj/RL-Project.git third_party/old-repo
   git -C third_party/old-repo checkout 3f66910
   ```
   Without it, the old-versus-new tests are skipped. `runs/` is only available from the zip.
3. Python 3.12, a new virtual environment, then `pip install -r requirements-lock.txt`.
4. `python -m pytest` from the project root.
5. Modal, if used: sign in to your own account and agree your own budget. No token is stored here.

Command examples in the docs use `.venv/Scripts/python` (Windows). QA reports mention scratch files on the original machine; those are not shared.

## Working in parallel
Use separate branches, pull before starting, and agree who runs which seeds. Record every run in `experiments/` and update docs/STATUS.md.
