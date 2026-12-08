"""Compare learned methods and scripted references from saved per-mission evaluations.

Usage: python -m eval.compare --root DIR --methods b4 b5 b6 b7 --seeds 0 1 2 3 4 --baseline b4
       --actions sampled --scripted DIR --out results/EXP-001
       [--split validation] [--policies NAME ...] [--resamples 10000] [--bootstrap-seed 0]
Reads <root>/<method>/seed<k>/eval_<split>_<actions>.npz, log.jsonl and config.json, and
<scripted>/eval_<split>_<policy>.npz. Writes <out>/summary.json and <out>/table.md.
Refuses missing files, evaluations whose headers or missions differ (including batch and device
of the learned methods), runs and evaluations recorded under different git commits, and runs
whose training configs differ in any key other than ALLOWED_CONFIG_DIFFERENCES.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from eval.bootstrap import (claim_supported, paired_difference, seeds_agreeing,
                            two_level_difference)
from eval.rl_eval import read_results
from eval.scripted_eval import DEFAULT as SCRIPTED

# metric: (array, better). Duplicate rate is a ratio of sums, computed per radio.
METRICS = {"capped_s": ("capped_s", "lower"), "detection": ("found", "higher"),
           "crash": ("crashed", "lower"), "duplicate_rate": (None, "lower"),
           "coverage": ("coverage", "higher")}
CLAIMED = ("capped_s", "detection")     # pre-registered comparisons (EXP-001)
MATCH = ("split", "split_range", "id_first", "id_last", "missions", "full_split", "physics",
         "difficulty", "drones", "size")
# Header fields added later; a header without one predates it and used this value (scalable
# teams: every evaluation before D-021 ran the original 3-drone team).
HEADER_DEFAULTS = {"drones": 3, "size": 42}
RL_MATCH = MATCH + ("actions", "batch", "device")   # sampled numbers depend on batch and device
# Training-config keys that may differ between the compared runs. Everything else (budget, lr,
# gamma, lam, clip, epochs, minibatches, entropy schedule, value_coef, max_grad_norm, particles,
# missions, radios, difficulty, chunk, shaping_coef, shaping_mask_terminal, flags, ...) must be
# identical, so the methods differ only in what defines them:
#   method  - the method itself (B4-B7 differ only here: configs/b*.yaml contain only `method`)
#   seed    - the replicate; runs of one method differ only here
#   device  - where a run was (resumed) trained; check_or_write_config already ignores it and it
#             is recorded in the manifests
# shaping_coef / shaping_mask_terminal are NOT allowed to differ: they are identical for all four
# methods and only read by B6, so a difference would mean a run was configured differently.
#   flags   - the research flag of a Phase 5 increment (G1: reward.expected_detection); an
#             increment and its parent differ only in its flag (guide rule 2)
ALLOWED_CONFIG_DIFFERENCES = ("method", "seed", "device", "flags")
# EXP-012: per-run provenance and the training map; the evaluated map is checked in the headers
# (MATCH "size"), the fine-tune source by its sha256 (init_sha256).
RUN_FIELDS = ("init_from", "init_sha256", "size", "drones")
EXP012_LABELS = ("g1t_sf", "g1t_sf_ft", "g1t_sf_scratch", "g1t_sf_x", "b4_sf")
CONFIG_METHOD = {"b4": "mappo", "b5": "ippo", "b6": "shaping", "b7": "coma", "g1": "mappo",
                 "g2_wi05": "mappo", "g2_wi10": "mappo",
                 "b4_hard": "mappo", "b5_hard": "ippo", "b6_hard": "shaping", "b7_hard": "coma",
                 "g1_hard": "mappo", "g1t": "mappo", "g1t_hard": "mappo", "g1_gamma1": "mappo",
                 "g1t_gamma0995": "mappo", "g1t_priv": "mappo", "g3a_priv": "mappo",
                 "g3_priv": "mappo", "g1t_noid": "mappo",
                 **{k: "mappo" for k in ("g1t_sf", "g1t_sf_ft", "g1t_sf_scratch", "g1t_sf_x",
                                         "b4_sf")}}
# Research flags that must be on for each label (all other flags off). QA G1 r2: a label cannot
# silently hold a run with other flags.
SIZE_FREE_FLAGS = ("reward.expected_detection", "reward.time_aligned", "actor.no_drone_id", "critic.pooled", "net.size_free")
LABEL_FLAGS = {"b4": (), "b5": (), "b6": (), "b7": (), "g1": ("reward.expected_detection",),
               "g2_wi05": ("reward.expected_detection", "credit.individual"),
               "g2_wi10": ("reward.expected_detection", "credit.individual"),
               "b4_hard": (), "b5_hard": (), "b6_hard": (), "b7_hard": (),
               "g1_hard": ("reward.expected_detection",),
               "g1t": ("reward.expected_detection", "reward.time_aligned"),
               "g1t_hard": ("reward.expected_detection", "reward.time_aligned"),
               "g1_gamma1": ("reward.expected_detection",),
               "g1t_gamma0995": ("reward.expected_detection", "reward.time_aligned"),
               # EXP-017 (private variant): parent, action only, G3
               "g1t_priv": ("reward.expected_detection", "reward.time_aligned"),
               "g3a_priv": ("reward.expected_detection", "reward.time_aligned"),
               "g3_priv": ("reward.expected_detection", "reward.time_aligned",
                           "credit.communication"),
               # Scalable teams (D-021): G1-T with the ID-free actor (EXP-011).
               "g1t_noid": ("reward.expected_detection", "reward.time_aligned", "actor.no_drone_id"),
               # EXP-012 (D-027): size-free source, fine-tune, short scratch, full scratch
               **{k: SIZE_FREE_FLAGS for k in ("g1t_sf", "g1t_sf_ft", "g1t_sf_scratch",
                                               "g1t_sf_x")},
               # EXP-014: vanilla MAPPO (B4 reward) on the size-free networks, trained at a rung
               "b4_sf": ("actor.no_drone_id", "critic.pooled", "net.size_free")}
LABEL_SETTINGS = {"g2_wi05": {"credit_w_individual": 0.5}, "g2_wi10": {"credit_w_individual": 1.0},
                  "g1t": {"gamma": 1.0, "time_cost": 0.01},
                  "g1t_hard": {"gamma": 1.0, "time_cost": 0.01},
                  "g1_gamma1": {"gamma": 1.0},
                  "g1t_gamma0995": {"gamma": 0.995, "time_cost": 0.01},
                  "g1t_priv": {"gamma": 1.0, "time_cost": 0.01, "comm_action": False},
                  "g3a_priv": {"gamma": 1.0, "time_cost": 0.01, "comm_action": True},
                  "g3_priv": {"gamma": 1.0, "time_cost": 0.01, "comm_action": True,
                              "credit_w_team": 1.0, "credit_w_communication": 0.5,
                              "byte_cost": 1e-5},
                  "g1t_noid": {"gamma": 1.0, "time_cost": 0.01},
                  "g1t_sf": {"gamma": 1.0, "time_cost": 0.01, "budget": 2_000_000},
                  "g1t_sf_x": {"gamma": 1.0, "time_cost": 0.01, "budget": 2_000_000},
                  "g1t_sf_ft": {"gamma": 1.0, "time_cost": 0.01, "budget": 300_000,
                                "actor_freeze_updates": 5},
                  "g1t_sf_scratch": {"gamma": 1.0, "time_cost": 0.01, "budget": 300_000,
                                     "actor_freeze_updates": 0},
                  "b4_sf": {"gamma": 0.995, "budget": 2_000_000, "actor_freeze_updates": 0}}
# Config fields added after EXP-001; a config.json without one predates it and used this default.
LATER_FIELDS = {"credit_w_team": 1.0, "credit_w_individual": 1.0, "time_cost": 0.01,
                "comm_action": False, "credit_w_communication": 0.5, "byte_cost": 1e-5, "drones": 3,
                "size": 42, "init_from": "", "init_sha256": "", "actor_freeze_updates": 0}
# Parent commits accepted by --parent-commit, each with the golden fingerprint proving that the
# newer code reproduces it with the newer flags off.
GOLDEN_PARENTS = {
    "b3bd823b34054321ca622371f9248bc6cd37bf5a": "tests/data/b4_cpu_fingerprint_b3bd823.json",
    "515a5b06ab52eed91adf3a842e845ab3da8a724d": "tests/data/g1_cpu_fingerprint_4c17303.json",
    "a44b78477733227dabf334a6a388b4ec011e91a8": "tests/data/g1t_cpu_fingerprint_a44b784.json",
    # EXP-004 hard-task G1 runs and hard scripted references (EXP-009 parent).
    "158a0e3152b414a08d4c37067ffd494e3e223548": "tests/data/g1_hard_cpu_fingerprint_158a0e3.json",
    # EXP-011 g1t_noid runs (EXP-012 Gate S parent). Recorded on the implementer's laptop at
    # 61791fc (D-025: fingerprints are machine-specific; checked on the same machine).
    "61791fc867073f5e526095a7c2f81a69cb1eff49": "tests/data/g1t_noid_cpu_fingerprint_61791fc.json",
}
KL_MAX, CLIP_BAND, ENTROPY_FLOOR = 0.03, (0.05, 0.3), 0.1


class CompareError(SystemExit):
    """Inputs are missing or not comparable."""


# ---- metrics ---------------------------------------------------------------------------
def radio_metrics(arrays: dict) -> dict:
    """{metric: per-radio values (radios,)} of one evaluation."""
    out = {}
    for name, (key, _) in METRICS.items():
        if key is None:
            out[name] = arrays["duplicate_scans"].sum(1) / np.maximum(1, arrays["searches"].sum(1))
        else:
            out[name] = np.asarray(arrays[key], float).mean(1)
    return out


def overall(arrays: dict) -> dict:
    """Mean over radios of each per-radio metric (as eval.rl_eval.summarize)."""
    return {k: float(v.mean()) for k, v in radio_metrics(arrays).items()}


def mean_sd(values) -> dict:
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "per_seed": [float(x) for x in v]}


# ---- PPO diagnostics -------------------------------------------------------------------
def read_log(path) -> list:
    """Training log rows, de-duplicated by update index (last row wins), sorted."""
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[int(row["update"])] = row
    return [rows[k] for k in sorted(rows)]


def diagnostics(rows: list, budget: int) -> dict:
    """Gate 4 PPO diagnostics of one run and the list of failed checks."""
    if not rows:
        return {"updates": 0, "gate4_failures": ["empty log"]}
    col = {k: np.array([float(r.get(k, np.nan)) for r in rows])
           for k in ("kl", "clipfrac", "explained_variance", "entropy", "steps")}
    nan = any(isinstance(v, float) and math.isnan(v) for r in rows for v in r.values())
    clip = col["clipfrac"]
    ev, ent = col["explained_variance"], col["entropy"]
    d = {"updates": len(rows), "final_steps": int(col["steps"][-1]),
         "mean_kl": float(np.mean(col["kl"])), "mean_clipfrac": float(np.mean(clip)),
         "clip_in_band": float(np.mean((clip >= CLIP_BAND[0]) & (clip <= CLIP_BAND[1]))),
         "ev_first10": float(np.mean(ev[:10])), "ev_last10": float(np.mean(ev[-10:])),
         "entropy_first": float(ent[0]), "entropy_last": float(ent[-1]), "nan": nan}
    early = col["steps"] < 0.5 * budget
    fail = []
    if not d["mean_kl"] < KL_MAX:
        fail.append(f"mean KL {d['mean_kl']:.4f} >= {KL_MAX}")
    if not CLIP_BAND[0] <= d["mean_clipfrac"] <= CLIP_BAND[1]:
        fail.append(f"mean clip fraction {d['mean_clipfrac']:.3f} outside {CLIP_BAND}")
    if not d["ev_last10"] > d["ev_first10"]:
        fail.append("explained variance not rising")
    if (ent[early] < ENTROPY_FLOOR).any():
        fail.append(f"entropy < {ENTROPY_FLOOR} before 50% of the budget")
    if nan:
        fail.append("NaN in log")
    if col["steps"][-1] < budget:
        fail.append(f"budget not reached ({int(col['steps'][-1])} < {budget})")
    d["gate4_failures"] = fail
    return d


# ---- loading ---------------------------------------------------------------------------
def expected_files(root: Path, methods, seeds, split, actions, scripted: Path, policies) -> dict:
    runs = {(m, s): root / m / f"seed{s}" for m in methods for s in seeds}
    files = {}
    for (m, s), d in runs.items():
        files[(m, s)] = {"npz": d / f"eval_{split}_{actions}.npz", "log": d / "log.jsonl",
                         "config": d / "config.json"}
    for p in policies:
        files[("scripted", p)] = {"npz": scripted / f"eval_{split}_{p}.npz"}
    missing = [str(f) for group in files.values() for f in group.values() if not f.exists()]
    if missing:
        raise CompareError("missing expected files:\n  " + "\n  ".join(missing))
    return files


def check_same(items: list, keys) -> None:
    """Refuse evaluations whose headers differ on `keys` or that ran on other missions."""
    (name0, h0, a0), rest = items[0], items[1:]

    def get(h, k):
        return h.get(k, HEADER_DEFAULTS.get(k))
    for name, h, a in rest:
        diff = [k for k in keys if get(h, k) != get(h0, k)]
        if diff:
            raise CompareError(f"{name} differs from {name0} in " + ", ".join(
                f"{k}: {get(h, k)!r} vs {get(h0, k)!r}" for k in diff))
        if not np.array_equal(a["ids"], a0["ids"]) or list(a["radios"]) != list(a0["radios"]):
            raise CompareError(f"{name} was evaluated on other missions or radios than {name0}")


def check_commits(sources: dict, parent_commit: str | None = None,
                  parent_labels: tuple = ()) -> list:
    """Refuse when the runs and evaluations were produced by different git commits.

    `sources` maps a label to the list of commits recorded in its manifests; a missing commit
    (no manifest, or not a git checkout) is refused too, since it cannot be verified.
    `parent_commit` (opt-in, Phase 5) lets the labels starting with one of `parent_labels`
    (the baseline method and the scripted references) come from that earlier commit; every
    other label must still share one commit. This is allowed only because the increment's
    flag-off regression test proves the new code reproduces the parent bit for bit.
    Returns the sorted distinct commits (one element when the check passes).
    """
    if parent_commit:
        # One or more earlier commits (e.g. G1 runs at one commit, scripted references at an
        # older one); each needs a recorded golden fingerprint.
        allowed = [parent_commit] if isinstance(parent_commit, str) else list(parent_commit)
        unknown_parents = [c for c in allowed if c not in GOLDEN_PARENTS]
        if unknown_parents:
            raise CompareError(f"--parent-commit {', '.join(unknown_parents)} has no recorded golden "
                               f"fingerprint (known: {sorted(GOLDEN_PARENTS)})")
        rest = {k: v for k, v in sources.items() if not k.startswith(parent_labels)}
        parent = {k: v for k, v in sources.items() if k.startswith(parent_labels)}
        bad = sorted(k for k, v in parent.items() if any(c not in allowed for c in v))
        if bad:
            raise CompareError(f"--parent-commit {', '.join(allowed)}: these parent runs or scripted "
                               "references come from another commit: " + ", ".join(bad))
        used = {c for v in parent.values() for c in v}
        return sorted(set(check_commits(rest)) | used)
    unknown = sorted(k for k, v in sources.items() if not v or any(not c for c in v))
    if unknown:
        raise CompareError("no git commit recorded in the manifests of: " + ", ".join(unknown)
                           + " (cannot verify that all runs used the same code)")
    by_commit: dict = {}
    for label, commits in sources.items():
        for c in commits:
            by_commit.setdefault(c, set()).add(label)
    if len(by_commit) > 1:
        lines = [f"  {c}: " + ", ".join(sorted(v)[:6]) + (" ..." if len(v) > 6 else "")
                 for c, v in sorted(by_commit.items())]
        raise CompareError("runs and evaluations were produced by different git commits:\n"
                           + "\n".join(lines) + "\nRetrain or re-evaluate on one commit.")
    return sorted(by_commit)


def check_eval_commit(train: dict, evals: dict, eval_commit: str, is_ancestor=None) -> list:
    """`--eval-commit` (opt-in, EXP-015): the evaluations (every RL evaluation and scripted
    reference) all come from `eval_commit`, while the training runs still share one commit among
    themselves, and that training commit is an ancestor of `eval_commit` (later code evaluating
    earlier checkpoints; allowed because EXP-015 Gate T showed the validation analyses
    byte-identical and the same-machine equivalence 46/46 at the newer code).
    `train` maps an RL label to its training-manifest commits, `evals` maps every label to its
    evaluation commit. Returns the sorted distinct commits."""
    import re
    if not re.fullmatch(r"[0-9a-f]{40}", eval_commit or ""):
        raise CompareError(f"--eval-commit must be a full 40-character commit hash, got {eval_commit!r}")
    bad = sorted(k for k, c in evals.items() if c != eval_commit)
    if bad:
        raise CompareError(f"--eval-commit {eval_commit[:12]}: these evaluations come from another "
                           "commit (or none): " + ", ".join(bad))
    used = check_commits(train)
    is_ancestor = is_ancestor or _git_is_ancestor
    late = [c for c in used if not is_ancestor(c, eval_commit)]
    if late:
        raise CompareError(f"--eval-commit {eval_commit[:12]}: training commit(s) {', '.join(late)} "
                           "are not ancestors of the evaluation commit")
    return sorted(set(used) | {eval_commit})


def _git_is_ancestor(old: str, new: str) -> bool:
    import subprocess
    r = subprocess.run(["git", "merge-base", "--is-ancestor", old, new],
                       cwd=Path(__file__).resolve().parents[1], capture_output=True)
    return r.returncode == 0


def train_commits(run_dir: Path) -> list:
    """git_commit of every manifest_train*.json in a run directory (one per invocation)."""
    found = [json.loads(p.read_text(encoding="utf-8")).get("git_commit")
             for p in sorted(run_dir.glob("manifest_train*.json"))]
    return found or [None]       # no training manifest: refused as "no commit recorded"


def check_exp012_run(label: str, cfg: dict, header: dict, where) -> None:
    """EXP-012 labels (Gate S2 QA attempt 1, blocker 2): the source is trained at 3 drones on the
    42 m map; only the fine-tune has a fine-tune source; a run trained at a rung is evaluated at
    that rung (the training team and map equal the evaluation header's)."""
    train = (int(cfg.get("drones", 3)), int(cfg.get("size", 42)))
    evaluated = (int(header.get("drones", 3)), int(header.get("size", 42)))
    has_init = bool(cfg.get("init_from")) or bool(cfg.get("init_sha256"))
    if label == "g1t_sf" and train != (3, 42):
        raise CompareError(f"{where}: {label} must be trained at 3 drones / 42 m, got {train}")
    if (label == "g1t_sf_ft") != has_init:
        raise CompareError(f"{where}: init_from must be set for g1t_sf_ft only (label {label})")
    if label != "g1t_sf" and train != evaluated:
        raise CompareError(f"{where}: {label} trained at {train} but evaluated at {evaluated}")


def check_label_settings(label: str, cfg: dict, where) -> None:
    """Refuse a run whose config differs from its label's fixed settings (LABEL_SETTINGS)."""
    for k, v in LABEL_SETTINGS.get(label, {}).items():
        if cfg.get(k, LATER_FIELDS.get(k)) != v:
            raise CompareError(f"{where}: {k} = {cfg.get(k)!r}, label {label} requires {v!r}")


def check_finetune_sources(files: dict, methods, seeds) -> None:
    """EXP-012 (Gate S2 QA attempt 2, blocker 1): when the source/zero-shot label g1t_sf and the
    fine-tune g1t_sf_ft are compared, fine-tune seed k must start from source seed k: its
    init_sha256 equals the final_sha256 in g1t_sf/seed<k>/done.json."""
    if not {"g1t_sf", "g1t_sf_ft"} <= set(methods):
        return
    for s in seeds:
        src = files[("g1t_sf", s)]["config"].parent / "done.json"
        ft = files[("g1t_sf_ft", s)]["config"]
        if not src.exists():
            raise CompareError(f"{src} missing: cannot check the fine-tune source of seed {s}")
        want = json.loads(src.read_text(encoding="utf-8"))["final_sha256"]
        got = json.loads(ft.read_text(encoding="utf-8")).get("init_sha256")
        if got != want:
            raise CompareError(f"{ft}: init_sha256 {str(got)[:12]} is not g1t_sf seed {s}'s "
                               f"final.pt ({want[:12]})")


def check_configs(configs: dict) -> None:
    """Refuse when run configs differ in a key outside ALLOWED_CONFIG_DIFFERENCES."""
    (name0, c0), rest = next(iter(configs.items())), list(configs.items())[1:]
    bad = []

    def get(c, k):
        return c.get(k, LATER_FIELDS.get(k, "<missing>"))
    for name, c in rest:
        for k in sorted(set(c) | set(c0)):
            if k in LABEL_SETTINGS.get(name.split("/")[0], {}) or k in LABEL_SETTINGS.get(name0.split("/")[0], {}):
                continue                                   # the swept setting itself (checked per label)
            if k in RUN_FIELDS and any(n.split("/")[0] in EXP012_LABELS for n in (name, name0)):
                continue                                   # EXP-012 provenance (see RUN_FIELDS)
            if k not in ALLOWED_CONFIG_DIFFERENCES and get(c, k) != get(c0, k):
                bad.append(f"  {name}: {k} = {get(c, k)!r} vs {get(c0, k)!r} in {name0}")
    if bad:
        raise CompareError("training configs differ in keys other than "
                           + "/".join(ALLOWED_CONFIG_DIFFERENCES) + ":\n" + "\n".join(bad))


def load(args) -> tuple:
    """Headers, arrays and logs of every expected evaluation, checked for comparability."""
    root, scripted = Path(args.root), Path(args.scripted)
    files = expected_files(root, args.methods, args.seeds, args.split, args.actions, scripted,
                           args.policies)
    rl, sc, logs, configs, commits = {}, {}, {}, {}, {}
    train_src, eval_src = {}, {}    # for --eval-commit
    for (m, s), f in files.items():
        header, arrays = read_results(f["npz"])
        if m == "scripted":
            sc[s] = (header, arrays)
            commits[f"scripted/{s}"] = [(header.get("provenance") or {}).get("git_commit")]
            eval_src[f"scripted/{s}"] = commits[f"scripted/{s}"][0]
            continue
        cfg = json.loads(f["config"].read_text(encoding="utf-8"))
        if m in LABEL_FLAGS:
            on = sorted(k for k, v in (cfg.get("flags") or {}).items() if v)
            if on != sorted(LABEL_FLAGS[m]):
                raise CompareError(f"{f['config']}: flags on {on}, but label {m} requires "
                                   f"{sorted(LABEL_FLAGS[m])}")
            check_label_settings(m, cfg, f["config"])
            if m in EXP012_LABELS:
                check_exp012_run(m, cfg, header, f["config"])
        if m in CONFIG_METHOD and header.get("method") != CONFIG_METHOD[m]:
            raise CompareError(f"{f['npz']} is method {header.get('method')!r}, expected "
                               f"{CONFIG_METHOD[m]!r} for {m}")
        if header.get("seed") != s or cfg.get("seed") != s:
            raise CompareError(f"{f['npz']}: seed {header.get('seed')} / config seed "
                               f"{cfg.get('seed')} is not seed{s}")
        rl[(m, s)] = (header, arrays)
        configs[f"{m}/seed{s}"] = cfg
        commits[f"{m}/seed{s}"] = (train_commits(f["config"].parent)
                                   + [(header.get("provenance") or {}).get("git_commit")])
        train_src[f"{m}/seed{s}"] = train_commits(f["config"].parent)
        eval_src[f"{m}/seed{s}"] = (header.get("provenance") or {}).get("git_commit")
        logs[(m, s)] = diagnostics(read_log(f["log"]), int(cfg["budget"]))
    shas = [h["checkpoint_sha256"] for h, _ in rl.values()]
    if len(set(shas)) != len(shas):
        raise CompareError("the same checkpoint appears under more than one method/seed")
    items = [(f"{m}/seed{s}", h, a) for (m, s), (h, a) in rl.items()]
    check_same(items, RL_MATCH)
    check_configs(configs)
    check_finetune_sources(files, args.methods, args.seeds)
    check_same(items[:1] + [(f"scripted/{p}", h, a) for p, (h, a) in sc.items()], MATCH)
    eval_commit = getattr(args, "eval_commit", None)
    if eval_commit and getattr(args, "parent_commit", None):
        raise CompareError("--eval-commit and --parent-commit cannot be combined")
    if eval_commit:
        git_commits = check_eval_commit(train_src, eval_src, eval_commit)
    else:
        git_commits = check_commits(commits, getattr(args, "parent_commit", None),
                                    (f"{args.baseline}/", "scripted/"))
    return rl, sc, logs, files, git_commits


# ---- comparison ------------------------------------------------------------------------
def stack(rl: dict, method: str, seeds, key: str) -> np.ndarray:
    return np.stack([np.asarray(rl[(method, s)][1][key], float) for s in seeds])


def compare(args) -> dict:
    rl, sc, logs, files, git_commits = load(args)
    from eval.provenance import file_sha256
    h0 = next(iter(rl.values()))[0]
    radios = [str(r) for r in next(iter(rl.values()))[1]["radios"]]
    boot = {"resamples": args.resamples, "seed": args.bootstrap_seed}
    setting = {k: h0.get(k, HEADER_DEFAULTS.get(k)) for k in RL_MATCH + ("split_range",)}
    for k in ("drones", "size"):      # original team / map: summaries stay byte-identical
        if setting[k] == HEADER_DEFAULTS[k]:
            del setting[k]
    out = {"setting": setting,
           "git_commits": git_commits,
           "methods": {}, "scripted": {}, "differences": {}, "scripted_vs_baseline": {},
           "diagnostics": {f"{m}/seed{s}": d for (m, s), d in logs.items()},
           "inputs": {str(f): file_sha256(f) for g in files.values() for f in g.values()},
           "bootstrap": boot, "radios": radios,
           "devices": sorted({str(h.get("device")) for h, _ in rl.values()})}
    for m in args.methods:
        per = [overall(rl[(m, s)][1]) for s in args.seeds]
        rad = [radio_metrics(rl[(m, s)][1]) for s in args.seeds]
        out["methods"][m] = {
            "seeds": list(args.seeds),
            **{k: mean_sd([p[k] for p in per]) for k in METRICS},
            "per_radio": {k: dict(zip(radios, np.mean([r[k] for r in rad], 0).tolist()))
                          for k in METRICS}}
    for p, (h, a) in sc.items():
        out["scripted"][p] = {**overall(a), "per_radio": {
            k: dict(zip(radios, v.tolist())) for k, v in radio_metrics(a).items()}}
    base = args.baseline
    for m in args.methods:
        if m == base:
            continue
        out["differences"][m] = {}
        for k in CLAIMED:
            key, better = METRICS[k]
            a, b = stack(rl, m, args.seeds, key), stack(rl, base, args.seeds, key)
            i = two_level_difference(a, b, args.resamples, args.bootstrap_seed)
            agree, n = seeds_agreeing(a, b, better)
            out["differences"][m][k] = {"better": better, "diff": i.mean, "low": i.low,
                                        "high": i.high, "seeds_agreeing": agree, "seeds": n,
                                        "claim": bool(claim_supported(i, agree, n, better))}
    for p, (h, arr) in sc.items():
        out["scripted_vs_baseline"][p] = {}
        for k in CLAIMED:
            key, better = METRICS[k]
            b = stack(rl, base, args.seeds, key).mean(0)
            i = paired_difference(np.asarray(arr[key], float), b, args.resamples,
                                  args.bootstrap_seed)
            out["scripted_vs_baseline"][p][k] = {"better": better, "diff": i.mean, "low": i.low,
                                                 "high": i.high,
                                                 "scripted_better": i.improves(better)}
    if "b1_sweep" in out["scripted"]:
        out["baseline_beats_b1_sweep"] = (out["methods"][base]["capped_s"]["mean"]
                                          < out["scripted"]["b1_sweep"]["capped_s"])
    return out


# ---- report ----------------------------------------------------------------------------
def fmt(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def table(s: dict, baseline: str) -> str:
    st = s["setting"]
    lines = [f"# Comparison ({st['split']} {st['id_first']}-{st['id_last']}, {st['missions']} "
             f"missions x {len(s['radios'])} radios, {st['physics']}, {st['difficulty']}, "
             f"actions {st['actions']}"
             # Team size only when it is not the original 3, so earlier tables stay byte-identical.
             + (f", {st['drones']} drones" if st.get("drones", 3) != 3 else "")
             + (f", {st['size']} m map" if st.get("size", 42) != 42 else "") + ")", ""]
    if s.get("git_commits"):
        lines += ["Code: git commit " + ", ".join(s["git_commits"]), ""]
    if not st["full_split"]:
        lines += ["**PARTIAL SPLIT: these numbers are not the pre-registered evaluation.**", ""]
    if len(s["devices"]) > 1:
        lines += [f"Note: evaluations ran on different devices {s['devices']}.", ""]
    lines += ["## Methods (mean ± SD over seeds; scripted: one deterministic run)", "",
              "| method | seeds | capped time (s) | detection | crash | duplicate rate | coverage |",
              "|---|---|---|---|---|---|---|"]
    for m, r in s["methods"].items():
        lines.append(f"| {m} | {len(r['seeds'])} | " + " | ".join(
            f"{fmt(r[k]['mean'])} ± {fmt(r[k]['sd'])}" for k in METRICS) + " |")
    for p, r in s["scripted"].items():
        lines.append(f"| {p} | - | " + " | ".join(fmt(r[k]) for k in METRICS) + " |")
    for k, label in (("capped_s", "capped time (s)"), ("detection", "detection")):
        lines += ["", f"## Per radio: {label} (exploratory)", "",
                  "| method | " + " | ".join(s["radios"]) + " |",
                  "|---|" + "---|" * len(s["radios"])]
        rows = [(m, r["per_radio"][k]) for m, r in s["methods"].items()]
        rows += [(p, r["per_radio"][k]) for p, r in s["scripted"].items()]
        for name, v in rows:
            lines.append(f"| {name} | " + " | ".join(fmt(v[r]) for r in s["radios"]) + " |")
    b = s["bootstrap"]
    lines += ["", f"## Differences vs {baseline} (method - {baseline}; two-level bootstrap, "
              f"{b['resamples']} resamples)", "",
              "| method | metric | better | difference | 95% interval | seeds agreeing | gain claim |",
              "|---|---|---|---|---|---|---|"]
    for m, d in s["differences"].items():
        for k, r in d.items():
            lines.append(f"| {m} | {k} | {r['better']} | {fmt(r['diff'])} | "
                         f"[{fmt(r['low'])}, {fmt(r['high'])}] | {r['seeds_agreeing']}/{r['seeds']}"
                         f" | {'yes' if r['claim'] else 'no'} |")
    lines += ["", f"## Scripted references vs {baseline} (scripted - {baseline}; mission-level "
              f"bootstrap, {baseline} averaged over seeds)", "",
              "| policy | metric | difference | 95% interval | scripted better |",
              "|---|---|---|---|---|"]
    for p, d in s["scripted_vs_baseline"].items():
        for k, r in d.items():
            lines.append(f"| {p} | {k} | {fmt(r['diff'])} | [{fmt(r['low'])}, {fmt(r['high'])}]"
                         f" | {'yes' if r['scripted_better'] else 'no'} |")
    if "baseline_beats_b1_sweep" in s and not s["baseline_beats_b1_sweep"]:
        lines += ["", f"**{baseline} does not beat B1 sweep on capped time: training is suspect "
                  "(EXP-001).**"]
    lines += ["", "## PPO diagnostics (Gate 4)", "",
              "| run | updates | mean KL | mean clip | clip in band | EV first10 | EV last10 | "
              "entropy first | entropy last | Gate 4 failures |", "|---|" + "---|" * 9]
    for run, d in s["diagnostics"].items():
        if not d["updates"]:
            lines.append(f"| {run} | 0 | | | | | | | | {'; '.join(d['gate4_failures'])} |")
            continue
        lines.append(f"| {run} | {d['updates']} | {d['mean_kl']:.4f} | {fmt(d['mean_clipfrac'])} | "
                     f"{fmt(d['clip_in_band'], 2)} | {fmt(d['ev_first10'], 2)} | "
                     f"{fmt(d['ev_last10'], 2)} | {fmt(d['entropy_first'])} | "
                     f"{fmt(d['entropy_last'])} | {'; '.join(d['gate4_failures']) or 'none'} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--actions", required=True, choices=["sampled", "mode"])
    parser.add_argument("--scripted", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--policies", nargs="+", default=SCRIPTED)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--parent-commit", nargs="+", default=None,
                        help="Phase 5 only: the baseline runs and scripted references may come "
                             "from this earlier commit (needs the flag-off regression test)")
    parser.add_argument("--eval-commit", default=None,
                        help="EXP-015 only: all evaluations come from this one later commit; the "
                             "training runs share one commit that is its ancestor")
    args = parser.parse_args(argv)
    if args.baseline not in args.methods:
        raise CompareError(f"baseline {args.baseline} is not among --methods")
    from eval.provenance import write_manifest
    summary = compare(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary["provenance"] = write_manifest(out, "compare", {"device": "cpu"})
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str),
                                      encoding="utf-8")
    text = table(summary, args.baseline)
    (out / "table.md").write_text(text, encoding="utf-8")
    enc = sys.stdout.encoding or "utf-8"
    print(text.encode(enc, "replace").decode(enc))


if __name__ == "__main__":
    main()
