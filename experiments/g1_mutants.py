"""Mutation check for the G1 tests (QA G1). EDITS SOURCE FILES IN PLACE (restoring each one afterwards): run it only on a copy of the repository. Usage: python g1_mutants.py ROOT PYTHON"""
import subprocess, sys, pathlib
root = pathlib.Path(sys.argv[1]); py = sys.argv[2]
M = [
 ("q_after_miss_update", "algos/mappo.py", 'q = belief.detection_probability(info["scans"], info["positions"], t)',
  'q = (belief.update(info, t), belief.detection_probability(info["scans"], info["positions"], t))[1]'),
 ("no_crash_zero", "algos/mappo.py", 'torch.where(crash, torch.zeros_like(q), q)', 'q'),
 ("discount_no_q", "algos/rewards.py", 'discount = gamma * (1.0 - q)', 'discount = gamma * torch.ones_like(q)'),
 ("survival_includes_t", "algos/rewards.py", 'miss = torch.cat([torch.ones_like(q[:1]), 1.0 - q[:-1]])', 'miss = 1.0 - q'),
 ("train_terminates", "algos/mappo.py", 'terminate_on_detection=not self.g1', 'terminate_on_detection=True'),
 ("vloss_unweighted", "algos/mappo.py", 'v_loss = (w * v_err2).sum() / total', 'v_loss = v_err2.sum() / total'),
 ("piloss_unweighted", "algos/mappo.py", 'pi_loss = -(w[:, None] * surr).sum() / denom', 'pi_loss = -surr.sum() / denom'),
 ("ent_unweighted", "algos/mappo.py", 'ent = (w[:, None] * entropy).sum() / denom', 'ent = entropy.sum() / denom'),
 ("advnorm_unweighted", "algos/mappo.py", 'return (adv - wm) / (wv.sqrt() + 1e-8)', 'return (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)'),
 ("budget_simulated", "algos/mappo.py", '["survival"] * r.mask).sum())', '["survival"] * 0 + r.mask).sum())'),
 ("env_time_last", "sim/env_core.py", 'self.time[detected & ~self.found] = t', 'self.time[detected] = t'),
 ("crash_reward_dropped", "algos/rewards.py", 'reward = (q - cost - crash) * mask', 'reward = (q - cost) * mask'),
 ("g1_reward_unused", "algos/mappo.py", 'reward, discount = terms["reward"], terms["discount"]', 'discount = terms["discount"]'),
 ("weights_not_normalised", "algos/mappo.py", 'return w / w.mean()', 'return w'),
]
for name, f, old, new in M:
    p = root / f; src = p.read_text(encoding="utf-8")
    assert src.count(old) == 1, (name, src.count(old))
    p.write_text(src.replace(old, new), encoding="utf-8")
    try:
        r = subprocess.run([py, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_g1.py", "tests/test_env_core.py"],
                           cwd=root, capture_output=True, text=True, timeout=900)
        out = r.stdout.strip().splitlines()
        failed = [l for l in out if l.startswith("FAILED")]
        print(name, "CAUGHT" if r.returncode else "SURVIVED", failed[:1] or out[-1:], flush=True)
    finally:
        p.write_text(src, encoding="utf-8")
