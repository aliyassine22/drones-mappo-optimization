"""Run the golden-fingerprint tests in a clean, recorded Linux CPU environment (Gate S0, QA note 4).

On the development laptop the six golden tests stopped reproducing after 2026-12-04, even at the
untouched commit e89ba02 (local environment drift of unknown cause). This runs them on Modal CPU
in an image pinned to requirements-lock.txt (Python 3.12, numpy 1.26.3, scipy 1.13.1, torch
2.5.1 CPU wheel), at several commits, so the result does not depend on the laptop:

    modal run cloud/modal_goldens.py --commits e89ba02,a44b784,<branch commit>

Each commit is checked out from a copy of the local .git; the commits must exist locally.
Prints pytest's summary per commit and the library versions. No result files are written.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]


def _git_dir() -> Path:
    """The repository's git directory. In a git worktree `.git` is a file, so use the common
    directory, which holds every commit (needed to check out a commit in the image)."""
    out = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout.strip()
    return (ROOT / out).resolve()


GOLDEN_TESTS = [
    "tests/test_g1.py::test_flag_off_reproduces_b4_of_commit_b3bd823_bit_for_bit",
    "tests/test_g1t.py::test_g1t_reproduces_its_golden_fingerprint_from_a44b784",
    "tests/test_g1t_hard_and_ablation.py::test_hard_task_g1_reproduces_its_golden_fingerprint_from_158a0e3",
    "tests/test_g2.py::test_flag_off_reproduces_g1_and_b4_bit_for_bit",
    "tests/test_private_reports.py::test_standard_and_hard_scripted_outcomes_and_beliefs_match_commit_fff77cd",
    "tests/test_private_reports.py::test_b4_and_g1_fingerprints_unchanged",
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install("numpy==1.26.3", "scipy==1.13.1", "PyYAML==6.0.2", "gymnasium==1.4.0",
                 "pettingzoo==1.27.0", "pybullet==3.2.7", "pytest==8.3.5")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
    .add_local_dir(str(_git_dir()) if modal.is_local() else "/nonexistent", "/root/git/.git",
                   copy=True)
)
app = modal.App("drone-marl-goldens", image=image)


@app.function(cpu=4.0, memory=8 * 1024, timeout=3600)
def goldens(commit: str) -> dict:
    import numpy
    import scipy
    import torch
    work = f"/root/c_{commit}"
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", "/root/git", work], check=True)
    subprocess.run(["git", "-C", work, "checkout", "-q", "-f", commit], check=True)
    head = subprocess.run(["git", "-C", work, "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    tests = [t for t in GOLDEN_TESTS if Path(work, t.split("::")[0]).exists()]
    r = subprocess.run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore",
                        "-rfE", *tests], cwd=work, capture_output=True, text=True)
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    return {"commit": head, "rc": r.returncode, "summary": lines[-8:],
            "versions": {"numpy": numpy.__version__, "scipy": scipy.__version__,
                         "torch": torch.__version__}}


@app.local_entrypoint()
def main(commits: str):
    for res in goldens.map([c for c in commits.split(",") if c]):
        print(json.dumps(res, indent=1))
