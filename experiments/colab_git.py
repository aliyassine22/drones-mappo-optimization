"""Token-safe git helpers for the Colab notebooks (private repository).

The GitHub token is never placed in a URL or on a command line. It is passed to the single git
command through environment-only git config (GIT_CONFIG_COUNT / _KEY_n / _VALUE_n), as an
`http.https://github.com/.extraheader` Authorization header. Clone, fetch and merge then use the
clean URL, so .git/config, FETCH_HEAD and the reflogs contain no secret. After every git
operation the whole .git folder is scanned for the token (and for its base64 header form) and a
clear error is raised if it is found.

The block between the markers is copied verbatim into the setup cells of
notebooks/02_train_baselines.ipynb and notebooks/01_walkthrough.ipynb (the first clone happens
before this module can be imported). tests/test_colab_git.py checks that the copies are identical.
"""
# --- colab_git begin ---
import base64
import json
import os
import subprocess
from pathlib import Path


def require_token(token):
    """The token as a stripped non-empty string, or a clear error (never echoes the value)."""
    if not isinstance(token, str) or not token.strip():
        raise RuntimeError("The GITHUB_TOKEN secret is missing or empty. Add it in Colab "
                           "(key icon on the left, name GITHUB_TOKEN, 'Notebook access' on).")
    return token.strip()


def _credential(token):
    return base64.b64encode(f"x-access-token:{token}".encode()).decode()


def git_env(token, base=None):
    """Environment for one git command: the token as an extraheader, set only in the env."""
    env = dict(os.environ if base is None else base)
    n = int(env.get("GIT_CONFIG_COUNT", "0") or 0)
    env["GIT_CONFIG_COUNT"] = str(n + 1)
    env[f"GIT_CONFIG_KEY_{n}"] = "http.https://github.com/.extraheader"
    env[f"GIT_CONFIG_VALUE_{n}"] = "AUTHORIZATION: basic " + _credential(token)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def scrub(text, token):
    """Text with the token and its base64 form masked."""
    return text.replace(token, "***").replace(_credential(token), "***")


def assert_token_not_on_disk(folder, token):
    """Raise if the token (or its base64 header form) appears in any file under folder/.git."""
    secrets = [token.encode(), _credential(token).encode()]
    for p in sorted(Path(folder, ".git").rglob("*")):
        if p.is_file() and any(s in p.read_bytes() for s in secrets):
            raise RuntimeError(f"SECURITY: the GitHub token was found on disk in {p}. "
                               "Delete the repository folder and the Colab runtime, then re-run.")


def git(*args, token, cwd=None, scan=None):
    """Run git with the token in the environment only; return scrubbed output.

    `scan` is the repository folder whose .git is checked for the token afterwards.
    """
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                       env=git_env(token))
    out = scrub(r.stdout + r.stderr, token).strip()
    if scan is not None and Path(scan, ".git").is_dir():
        assert_token_not_on_disk(scan, token)
    if r.returncode != 0:
        raise RuntimeError("git " + args[0] + " failed (check the GITHUB_TOKEN secret and its "
                           "access to the repo): " + out[-600:])
    return out


def sync_code(repo_url, folder, branch, token, commit=None):
    """Clone or update `folder` and check out `commit` (detached) or the tip of `branch`.

    repo_url must be the clean URL. Returns (HEAD commit, why it was chosen).
    """
    token = require_token(token)
    folder = str(folder)
    if not Path(folder, ".git").is_dir():
        git("clone", "--branch", branch, repo_url, folder, token=token, scan=folder)
    g = lambda *a: git(*a, token=token, cwd=folder, scan=folder)  # noqa: E731
    g("remote", "set-url", "origin", repo_url)
    g("fetch", "origin")
    if commit:
        g("checkout", "--detach", commit)
        why = f"pinned by queue_config.json (commit {commit[:10]})"
    else:
        g("checkout", branch)
        g("merge", "--ff-only", f"origin/{branch}")
        why = f"tip of {branch} (first launch of this results folder)"
    return g("rev-parse", "HEAD"), why


def pinned_commit(queue_config):
    """The commit recorded in a queue_config.json path, or None when absent."""
    p = Path(queue_config)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8")).get("commit")
# --- colab_git end ---

