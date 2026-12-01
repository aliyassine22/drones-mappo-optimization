"""Mutation check for the EXP-006 mismatch plumbing (QA EXP-006 attempt 1).

EDITS SOURCE FILES IN PLACE (each one restored afterwards): run on a clean tree.
Usage: python -m experiments.exp006_mutants
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUTANTS = [
    ("cem_reads_true_radius", "baselines/cem_policies.py",
     "radius = DIFFICULTIES[env.difficulty.belief].radius", "radius = env.difficulty.radius"),
    ("env_ignores_drift_scale", "sim/env_core.py",
     "drift_scale=self.difficulty.drift_scale", "drift_scale=1.0"),
    ("env_uses_assumed_radius", "sim/env_core.py",
     "hit = searching & (distance <= self.difficulty.radius)",
     "hit = searching & (distance <= DIFFICULTIES[self.difficulty.belief].radius)"),
    ("true_sigma_never_applied", "sim/env_core.py",
     "self.scenario = make_scenario(self.ids, self.difficulty.report_sigma,",
     "self.scenario = make_scenario(self.ids, DIFFICULTIES[self.difficulty.belief].report_sigma,"),
    ("env_uses_assumed_pd", "sim/env_core.py",
     "< self.difficulty.detection_probability", "< DETECTION_PROBABILITY"),
    ("rl_eval_evaluates_training_world", "eval/rl_eval.py",
     'settings = {**settings, "difficulty": args.env_variant}', "settings = {**settings}"),
    ("actor_belief_uses_true_world", "belief/particles.py",
     "name = env.difficulty.belief", "name = env.difficulty.name"),
]


def main() -> int:
    survived = 0
    for name, rel, old, new in MUTANTS:
        p = ROOT / rel
        src = p.read_text(encoding="utf-8")
        assert src.count(old) == 1, (name, src.count(old))
        p.write_text(src.replace(old, new), encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                                "-p", "no:warnings", "tests/test_mismatch.py"], cwd=ROOT,
                               capture_output=True, text=True, timeout=1200)
            caught = r.returncode != 0
            survived += not caught
            print(name, "CAUGHT" if caught else "SURVIVED", flush=True)
        finally:
            p.write_text(src, encoding="utf-8")
    print(f"{len(MUTANTS) - survived}/{len(MUTANTS)} caught")
    return 1 if survived else 0


if __name__ == "__main__":
    raise SystemExit(main())
