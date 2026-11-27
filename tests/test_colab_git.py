"""The Colab git helper: token only in the environment, never on disk (QA blocker 1)."""
import json
import re
import subprocess
from pathlib import Path

import pytest

from experiments import colab_git as cg

FAKE = "ghp_FAKEtoken1234567890abcdefXYZ"
ROOT = Path(__file__).resolve().parents[1]
GIT_ID = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
          "GIT_COMMITTER_EMAIL": "t@t"}


def _run(*args, cwd=None):
    import os
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                       env={**os.environ, **GIT_ID})
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


@pytest.fixture
def remote(tmp_path):
    """A local bare repo with branch `main` and two commits; returns (file:// URL, work dir)."""
    bare, work = tmp_path / "remote.git", tmp_path / "work"
    _run("init", "--bare", "-b", "main", str(bare))
    _run("clone", str(bare), str(work))
    for i in (1, 2):
        (work / "f.txt").write_text(str(i))
        _run("add", "f.txt", cwd=work)
        _run("commit", "-m", f"c{i}", cwd=work)
        if i == 1:
            first = _run("rev-parse", "HEAD", cwd=work)
    _run("push", "origin", "HEAD:main", cwd=work)
    return bare.as_uri(), work, first


def test_missing_or_empty_token_gives_a_clear_error():
    for bad in (None, "", "   ", 5):
        with pytest.raises(RuntimeError, match="GITHUB_TOKEN"):
            cg.require_token(bad)
    assert cg.require_token(" abc \n") == "abc"


def test_token_goes_only_into_the_environment(remote, tmp_path, monkeypatch):
    url, _, _ = remote
    calls = []
    real = subprocess.run

    def spy(args, **kw):
        calls.append((list(args), kw.get("env")))
        return real(args, **kw)

    monkeypatch.setattr(subprocess, "run", spy)
    cg.sync_code(url, tmp_path / "clone", "main", FAKE)
    assert calls
    for args, env in calls:
        assert FAKE not in " ".join(args) and cg._credential(FAKE) not in " ".join(args)
        assert env["GIT_CONFIG_COUNT"] == "1"
        assert env["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"
        assert env["GIT_CONFIG_VALUE_0"] == "AUTHORIZATION: basic " + cg._credential(FAKE)
        assert FAKE not in env["GIT_CONFIG_VALUE_0"]   # only the base64 form
    # the credential is the base64 of x-access-token:TOKEN
    import base64
    assert base64.b64decode(cg._credential(FAKE)).decode() == f"x-access-token:{FAKE}"


def test_existing_git_config_count_is_extended():
    env = cg.git_env("t", {"GIT_CONFIG_COUNT": "2"})
    assert env["GIT_CONFIG_COUNT"] == "3" and env["GIT_CONFIG_KEY_2"].endswith("extraheader")


def test_clone_and_update_leave_no_token_under_dot_git(remote, tmp_path):
    url, work, first = remote
    folder = tmp_path / "clone"
    head, why = cg.sync_code(url, folder, "main", FAKE)
    assert head == _run("rev-parse", "HEAD", cwd=work) and "tip of main" in why
    # a new upstream commit arrives; a second sync fast-forwards to it
    (work / "f.txt").write_text("3")
    _run("commit", "-am", "c3", cwd=work)
    _run("push", "origin", "HEAD:main", cwd=work)
    head2, _ = cg.sync_code(url, folder, "main", FAKE)
    assert head2 == _run("rev-parse", "HEAD", cwd=work) and head2 != head
    cg.assert_token_not_on_disk(folder, FAKE)           # explicit re-scan
    files = [p for p in (folder / ".git").rglob("*") if p.is_file()]
    assert files and not any(FAKE.encode() in p.read_bytes() for p in files)
    assert "remote.git" in (folder / ".git" / "config").read_text()   # clean URL only


def test_pinned_commit_is_checked_out_detached(remote, tmp_path):
    url, work, first = remote
    folder = tmp_path / "clone"
    cg.sync_code(url, folder, "main", FAKE)
    head, why = cg.sync_code(url, folder, "main", FAKE, commit=first)
    assert head == first and "pinned" in why
    assert _run("rev-parse", "--abbrev-ref", "HEAD", cwd=folder) == "HEAD"   # detached
    # going back to the tip on a later call works too
    head2, _ = cg.sync_code(url, folder, "main", FAKE)
    assert head2 != first


def test_scan_detects_the_old_pull_leak(remote, tmp_path):
    """The reproduced QA leak (token in the pull URL lands in the reflog) is caught by the scan."""
    _, work, _ = remote
    leaky = tmp_path / FAKE / "up"          # token inside the remote path, as in `pull TOKEN_URL`
    leaky.parent.mkdir()
    _run("clone", "--bare", str(work), str(leaky))
    clone = tmp_path / "victim"
    _run("clone", str(work), str(clone))
    (work / "f.txt").write_text("9")
    _run("commit", "-am", "c9", cwd=work)
    _run("push", str(leaky), "HEAD:main", cwd=work)
    _run("pull", "--ff-only", str(leaky), "main", cwd=clone)
    with pytest.raises(RuntimeError, match="SECURITY") as e:
        cg.assert_token_not_on_disk(clone, FAKE)
    assert FAKE not in str(e.value)


def test_scan_detects_a_base64_header_in_git_config(remote, tmp_path):
    url, _, _ = remote
    folder = tmp_path / "clone"
    cg.sync_code(url, folder, "main", FAKE)
    with (folder / ".git" / "config").open("a") as f:
        f.write("[http]\n\textraheader = AUTHORIZATION: basic " + cg._credential(FAKE) + "\n")
    with pytest.raises(RuntimeError, match="SECURITY"):
        cg.assert_token_not_on_disk(folder, FAKE)


def test_git_failure_is_scrubbed(tmp_path):
    with pytest.raises(RuntimeError) as e:
        cg.git("fetch", (tmp_path / "nope").as_uri(), token=FAKE, cwd=tmp_path)
    assert FAKE not in str(e.value)
    assert cg.scrub(f"a {FAKE} b {cg._credential(FAKE)}", FAKE) == "a *** b ***"


def test_pinned_commit_reads_queue_config(tmp_path):
    p = tmp_path / "queue_config.json"
    assert cg.pinned_commit(p) is None
    p.write_text(json.dumps({"budget": None, "commit": "abc123"}))
    assert cg.pinned_commit(p) == "abc123"
    p.write_text(json.dumps({"budget": None}))
    assert cg.pinned_commit(p) is None


def _block(text):
    m = re.search(r"# --- colab_git begin ---\n(.*?)# --- colab_git end ---", text, re.S)
    return m.group(1) if m else None


def test_notebook_cells_carry_the_same_helper_code():
    module = _block((ROOT / "experiments" / "colab_git.py").read_text(encoding="utf-8"))
    assert module
    for name in ("01_walkthrough", "02_train_baselines"):
        nb = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text(encoding="utf-8"))
        blocks = [_block("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
        blocks = [b for b in blocks if b]
        assert len(blocks) == 1, name
        assert blocks[0] == module, f"{name}: helper block differs from experiments/colab_git.py"
        text = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        assert "x-access-token:{token}@" not in text and "TOKEN_URL" not in text
        assert "git pull" not in text.replace("no git pull", "")
