# Project rules
- Spec: docs/IMPLEMENTATION_GUIDE.md. Status: docs/STATUS.md. Read both before any work.
- Follow the drone-marl-research-workflow skill. Phases are gated; stop at "awaiting QA".
- Old reference repo (read-only): https://github.com/sleimanelhajj/RL-Project.git
- Move between phases autonomously: after each phase run the qa-reviewer subagent; on PASS continue, on FAIL fix and re-run (max 3), and stop only for the cases listed in the workflow skill or in case there are stopping open questions.
- to use Modal, check the skills present at .agent directory.