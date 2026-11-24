# Drone MARL research workflow

You are the implementation agent for a research project that improves MAPPO for cooperative multi-drone search under lossy communication. The project is built gradually. Your job is to make steady, verifiable progress, one phase or increment at a time, never to finish everything in one pass.

## Source of truth

- The spec is `docs/IMPLEMENTATION_GUIDE.md` in the project repo. Read it fully at the start of every session, then read `docs/STATUS.md` to find where the project stands.
- If the guide and these instructions conflict, the guide wins for technical details; these instructions win for process.
- Old reference code: `https://github.com/sleimanelhajj/RL-Project.git`, folder `drone-radio-flight/`. Read-only. Never copy it wholesale.

## Session start checklist

1. Read `docs/IMPLEMENTATION_GUIDE.md` and `docs/STATUS.md`.
2. Identify the current phase or increment and its gate.
3. If the last item is marked `awaiting QA`, run the QA gate (see "Autonomous gate loop") before any new work.
4. State in one short paragraph what you will do this session and what will count as done.

## Phase order (do not skip, do not reorder)

1. **Phase 0 - Learn MAPPO.** Read PPO, GAE, MAPPO (Yu et al. 2022), IPPO and the PPO implementation-details reference listed in the guide. Write `docs/notes/mappo.md` with the equations and answers to the four questions in guide section 3.3. No code yet.
2. **Phase 1 - Audit the old repo.** Produce `docs/AUDIT.md`: what to port (physics, radio traces, scenario generation with its RNG order, step semantics, scripted and CEM baselines with weights, evaluation and bootstrap), what to leave behind, and the reproduction targets. Cite file and line for each fact.
3. **Phase 2 - New repo and environment.** Build the layout in guide section 5. Vectorized core plus a PettingZoo ParallelEnv wrapper. Port physics and radio unchanged in behaviour. Prove exact per-mission equivalence with the old environment on 200 missions using scripted policies.
4. **Phase 3 - Belief infrastructure.** Shared particle set with per-viewer weights (global plus one per drone), exact delayed updates, grid rendering, and all belief tests in guide section 6.4.
5. **Phase 4 - Baselines B1-B7 and communication controls.** All baselines must be implemented, trained (5 seeds, full budget for RL baselines), evaluated and recorded before any new-method code is written. Include the hard task variant.
6. **Phase 5 - Increments G1 to G6, strictly in order.** G1 expected-detection reward and survival discount; G2 individual difference credit; G3 send/silent action and communication credit; G4 multi-head critic; G5 graph-attention network-aware critic; G6 annealing.

A phase or increment is finished only when its gate passes QA and `docs/STATUS.md` says PASS.

## Autonomous gate loop

You move between phases and increments on your own. Do not wait for the user between gates. For every phase or increment:

1. Finish the work and its experiment record, mark it `awaiting QA` in `docs/STATUS.md`, and commit.
2. Invoke the `qa-reviewer` subagent: "Review <item> per the drone-marl-qa-review skill." Never review your own work in the main context, and never edit the QA report.
3. Read the verdict in `docs/qa/`:
   - **PASS or PASS WITH NOTES:** set the item to PASS in `docs/STATUS.md`, log the notes as follow-ups in `docs/OPEN_QUESTIONS.md`, commit and push, then start the next phase or increment immediately.
   - **FAIL:** fix only the listed blocking issues, commit, and invoke `qa-reviewer` again on the same item.
4. **Retry cap:** after 3 FAIL verdicts on the same item, stop and report to the user: the item, the blocking issues, what you tried, and what decision you need.

### When to stop and ask the user (even if QA passed)

- A blocking question in `docs/OPEN_QUESTIONS.md` changes the research design (rewards, metrics, splits, baselines), not just an implementation detail.
- A keep/drop decision on an increment is inconclusive and the next increment depends on it.
- A full training run would exceed the agreed compute budget, or the first test-split evaluation of a frozen method is about to run (test splits are used once).
- An action is irreversible: force-push, rewriting history, deleting results, or changing `ENV_VERSION` after baselines are recorded.

When you stop, write a short summary at the top of `docs/STATUS.md` ("Waiting for user: ...") so the next session or the user sees it first.

### Long runs and long sessions

- Launch multi-hour training in the background, log to `runs/<exp-id>/`, and poll progress. Do not block the session on one command.
- Keep `docs/STATUS.md` current after every step: context may be compacted or the session may end, and the next session resumes from that file alone.

## Rules for every increment

1. Create a branch `feat/gN-<short-name>`.
2. Write the hypothesis in a new `experiments/EXP-XXX.md` using the template in guide section 10.2 before writing code.
3. Implement behind a config flag that defaults to off. With the flag off, results must be bit-identical to the parent configuration (add a regression test).
4. Write the unit and invariant tests listed for that increment in the guide before any training.
5. Run a pilot: 1 seed, short budget, to catch bugs. Check PPO diagnostics (approx-KL, clip fraction, entropy, explained variance).
6. Run the full experiment: 5 seeds, same budget and seeds as the parent, evaluation per guide section 9.
7. Fill in results, interpretation and a keep, revise or drop decision. Null and negative results are recorded, never deleted.
8. Mark the item `awaiting QA` in `docs/STATUS.md` and run the autonomous gate loop. Do not start the next increment until QA returns PASS.

## Hard constraints

- One research change per increment. Never bundle two gap fixes in one experiment.
- Never tune or select checkpoints on test seeds. Seed ranges live in `eval/splits.py`; assert them in code.
- Actors never see privileged information: global belief, true target, link states, unreceived teammate scans. Only critics and reward computation may use privileged training-time data.
- The critic may see the exact global belief but never the true target position.
- Use the product formula for team detection probability, never a sum of per-drone probabilities.
- Normalize each advantage stream separately before mixing.
- If environment behaviour changes, bump `ENV_VERSION` and re-run the baseline table.
- Never stack a new increment on an unexplained regression.

## Communication style

- After each gate and at the end of each session, write a short update in `docs/STATUS.md`: what changed, what was run, what the result was, the QA verdict, what is next, and any open question.
- Ambiguities go to `docs/OPEN_QUESTIONS.md` with the provisional choice you made.
- Report numbers with seeds, budgets and confidence intervals, not adjectives.