"""Run queue: code-version pinning per root and per-policy scripted skip (QA blocker 2, notes 1-2)."""
import json
import os
import subprocess

import pytest

from experiments import run_queue as rq

ID = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
      "GIT_COMMITTER_EMAIL": "t@t"}


def git(repo, *args):
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                       env={**os.environ, **ID})
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A tiny git repo standing in for the project; run_queue is pointed at it."""
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    (r / "a.py").write_text("x = 1\n")
    git(r, "add", "a.py")
    git(r, "commit", "-q", "-m", "one")
    monkeypatch.setattr(rq, "REPO", r)
    return r


def args(**kw):
    import argparse
    return argparse.Namespace(**{"budget": None, "missions": None, "eval_limit": None, **kw})


def test_first_use_pins_the_commit(repo, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    rq.check_config(root, args())
    cfg = json.loads((root / "queue_config.json").read_text())
    assert cfg["commit"] == git(repo, "rev-parse", "HEAD")
    assert cfg["budget"] is None


def test_same_commit_is_accepted_again(repo, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    rq.check_config(root, args())
    rq.check_config(root, args())          # must not raise


def test_first_use_refuses_a_dirty_tree_and_writes_nothing(repo, tmp_path):
    (repo / "a.py").write_text("x = 2\n")
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(SystemExit, match="tracked modifications"):
        rq.check_config(root, args())
    assert not (root / "queue_config.json").exists()


def test_untracked_files_do_not_count_as_dirty(repo, tmp_path):
    (repo / "scratch.txt").write_text("x")
    root = tmp_path / "root"
    root.mkdir()
    rq.check_config(root, args())


def test_later_use_from_another_commit_is_refused(repo, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    rq.check_config(root, args())
    pinned = git(repo, "rev-parse", "HEAD")
    (repo / "a.py").write_text("x = 2\n")
    git(repo, "commit", "-q", "-am", "two")
    with pytest.raises(SystemExit) as e:
        rq.check_config(root, args())
    msg = str(e.value)
    assert pinned in msg and "git checkout --detach" in msg and "new --root" in msg
    git(repo, "checkout", "-q", "--detach", pinned)       # going back to the pin works
    rq.check_config(root, args())


def test_later_use_with_modifications_is_refused(repo, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    rq.check_config(root, args())
    (repo / "a.py").write_text("x = 3\n")
    with pytest.raises(SystemExit, match="tracked modifications"):
        rq.check_config(root, args())


def test_old_root_without_a_commit_is_pinned_on_next_use(repo, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "queue_config.json").write_text(json.dumps(
        {"budget": None, "missions": None, "eval_limit": None}))
    rq.check_config(root, args())
    assert json.loads((root / "queue_config.json").read_text())["commit"]


def test_mixing_settings_is_still_refused(repo, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    rq.check_config(root, args())
    with pytest.raises(SystemExit, match="Do not mix"):
        rq.check_config(root, args(budget=800))


def test_status_shows_the_pinned_commit(repo, tmp_path, capsys):
    root = tmp_path / "root"
    root.mkdir()
    rq.print_status(root, ["b4"], [0])
    assert "pinned commit: - (not pinned yet" in capsys.readouterr().out
    rq.check_config(root, args())
    pinned = git(repo, "rev-parse", "HEAD")
    rq.print_status(root, ["b4"], [0])
    assert f"pinned commit: {pinned} (code is at this commit)" in capsys.readouterr().out
    (repo / "a.py").write_text("x = 2\n")
    git(repo, "commit", "-q", "-am", "two")
    rq.print_status(root, ["b4"], [0])
    assert "CODE IS AT" in capsys.readouterr().out


def test_scripted_step_runs_only_the_missing_policies(repo, tmp_path, monkeypatch):
    from eval.scripted_eval import DEFAULT
    root = tmp_path / "root"
    (root / "scripted").mkdir(parents=True)
    for p in DEFAULT[:2]:
        (root / "scripted" / f"eval_validation_{p}.json").write_text("{}")
    cmds = []
    monkeypatch.setattr(rq.Queue, "step", lambda self, step, m, s, cmd: cmds.append((step, cmd)))
    rq.main(["--root", str(root), "--only", "scripted"])
    (step, cmd), = cmds
    assert step == "scripted"
    given = cmd[cmd.index("--policies") + 1:]
    assert [p for p in given if p in DEFAULT] == DEFAULT[2:] and not set(DEFAULT[:2]) & set(given)
    # all present: nothing is run
    for p in DEFAULT:
        (root / "scripted" / f"eval_validation_{p}.json").write_text("{}")
    cmds.clear()
    rq.main(["--root", str(root), "--only", "scripted"])
    assert cmds == []
