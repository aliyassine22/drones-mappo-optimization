"""MAPPO training loop and the baselines B4 to B7 (guide sections 7 and 12)."""
from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from algos.atomic import atomic_save
from algos.comm_credit import communication_credit
from algos.critics import (ACTIONS, Actor, ActorComm, CentralCritic, CentralCriticID,
                           CounterfactualQ, LocalCritic, action_dist)
from algos.gae import gae
from algos.rewards import entropy_potential, expected_detection_terms, shaping
from algos.scalable import IdFreeActor, PooledCritic, SizeFreeActor, SizeFreeCritic
from belief.particles import GLOBAL, ParticleBelief
from belief.render import actor_obs, critic_obs, critic_obs_pooled, grids
from eval.splits import assert_train_ids, sample_train_ids
from sim.arena import arena, check_size
from sim.constants import COST, DRONES, RADIOS, SIZE
from sim.env_core import VecSearch
from sim.team import check as check_drones


METHODS = ("mappo", "ippo", "shaping", "coma")
DIFFICULTIES = ("standard", "hard", "private")


@dataclass
class Config:
    """Training configuration. Defaults follow guide section 12 (baseline B4)."""

    method: str = "mappo"              # mappo (B4) | ippo (B5) | shaping (B6) | coma (B7)
    seed: int = 0
    missions: int = 256
    budget: int = 2_000_000            # joint (mission) steps actually taken
    gamma: float = 0.995
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 5
    minibatches: int = 1               # the whole rollout in one step (OQ-1)
    lr: float = 3e-4
    entropy_start: float = 0.01
    entropy_end: float = 0.001
    value_coef: float = 0.5
    max_grad_norm: float = 10.0
    particles: int = 2048
    shaping_coef: float = 1.0
    shaping_mask_terminal: bool = True
    credit_w_team: float = 1.0         # G2 (guide 8): r_i = w_T r~ + w_I D_i; read only with
    credit_w_individual: float = 1.0   # the flag credit.individual (EXP-003 sweeps w_I)
    time_cost: float = 0.01            # G1-T (reward.time_aligned): cost per running step
    comm_action: bool = False          # G3 (EXP-017): send/silent action per drone
    credit_w_communication: float = 0.5  # G3: r_i = w_T r~ + w_C C_i (flag credit.communication)
    byte_cost: float = 1e-5            # G3: lambda, cost per attempted byte (guide 12)
    drones: int = DRONES               # team size (scalable teams, D-021); 3 = the original task
    size: int = SIZE                   # map side in m (EXP-012, sim.arena); 42 = the original map
    # EXP-012 fine-tuning: start actor, critic and value normaliser from a finished run's
    # final.pt (sha256 checked); keep the actor frozen for the first `actor_freeze_updates`.
    init_from: str = ""
    init_sha256: str = ""
    actor_freeze_updates: int = 0
    radios: tuple = RADIOS
    difficulty: str = "standard"       # standard | hard (guide 7.2) | private (EXP-007)
    device: str = "cuda"
    chunk: int = 1024                  # memory-bounded chunks; gradients equal a full batch
    log_every: int = 1
    # Research flags of the increments; all off here, so the baselines ignore them.
    flags: dict = field(default_factory=lambda: {
        "reward.expected_detection": False, "credit.individual": False,
        "credit.communication": False, "critic.multi_head": False, "critic.graph": False,
        "credit.anneal": False, "reward.time_aligned": False,
        # Scalable teams (D-021): actor without drone ID; critic with pooled, size-free inputs.
        "actor.no_drone_id": False, "critic.pooled": False,
        # EXP-012 (D-027): convolution + pooling networks that read any map size.
        "net.size_free": False})

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if self.difficulty not in DIFFICULTIES:
            raise ValueError(f"difficulty must be one of {DIFFICULTIES}, got {self.difficulty!r}")
        defaults = self.__dataclass_fields__["flags"].default_factory()
        unknown = set(self.flags) - set(defaults)
        if unknown:
            raise ValueError(f"unknown flags {sorted(unknown)}; known flags: {sorted(defaults)}")
        # A config file may set only the flags it changes; the others keep their defaults.
        self.flags = {**defaults, **self.flags}
        if self.flags["reward.expected_detection"] and self.method != "mappo":
            raise ValueError("G1 (reward.expected_detection) is built on B4 (method mappo) only")
        if self.flags["reward.time_aligned"] and not self.flags["reward.expected_detection"]:
            raise ValueError("G1-T (reward.time_aligned) is built on G1 (reward.expected_detection)")
        if self.flags["credit.individual"] and not self.flags["reward.expected_detection"]:
            raise ValueError("G2 (credit.individual) is built on G1 (reward.expected_detection)")
        if self.comm_action and self.method != "mappo":
            raise ValueError("comm_action (G3) is built on method mappo only")
        if self.flags["credit.communication"]:
            if not self.comm_action:
                raise ValueError("G3 (credit.communication) needs comm_action: true")
            if not self.flags["reward.expected_detection"]:
                raise ValueError("G3 (credit.communication) is built on G1 (reward.expected_detection)")
            if self.flags["credit.individual"]:
                raise ValueError("G3 is not stacked on G2 (D-017: G2 inconclusive, not stacked)")
        self.drones = check_drones(self.drones)
        scalable = [k for k in ("actor.no_drone_id", "critic.pooled", "net.size_free")
                    if self.flags[k]]
        if self.comm_action and (scalable or self.drones != DRONES):
            raise ValueError("comm_action (G3, EXP-017) is defined for the original 3-drone task "
                             f"and networks only, not with {scalable or self.drones} (D-035)")
        if scalable and self.method != "mappo":
            raise ValueError(f"{scalable} are built on the mappo critic path (B4/G1/G1-T) only")
        if self.flags["critic.pooled"] and self.flags["credit.individual"]:
            raise ValueError("critic.pooled replaces V(s); G2's V(s, i) is not supported with it")
        if self.drones != DRONES:
            missing = [k for k in ("actor.no_drone_id", "critic.pooled") if not self.flags[k]]
            if missing:
                raise ValueError(f"drones={self.drones} needs the size-free networks; turn on "
                                 f"{missing} (the default networks are built for {DRONES} drones)")
        self.size = check_size(self.size)
        if self.flags["net.size_free"] and not (self.flags["actor.no_drone_id"]
                                                and self.flags["critic.pooled"]):
            raise ValueError("net.size_free is built on actor.no_drone_id and critic.pooled")
        if self.size != SIZE and not self.flags["net.size_free"]:
            raise ValueError(f"size={self.size} needs net.size_free (the other networks are "
                             f"built for the {SIZE} m map)")
        if self.size != SIZE and self.difficulty != "standard":
            raise ValueError("other map sizes are defined for the standard task only")
        if bool(self.init_from) != bool(self.init_sha256):
            raise ValueError("init_from and init_sha256 go together")
        if self.actor_freeze_updates and not self.init_from:
            raise ValueError("actor_freeze_updates is for fine-tuning (init_from) only")


class ValueNorm:
    """Running mean and standard deviation of value targets (per head)."""

    def __init__(self) -> None:
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x: torch.Tensor) -> None:
        mean, var, n = float(x.mean()), float(x.var(unbiased=False)), x.numel()
        delta, total = mean - self.mean, self.count + n
        m2 = self.var * self.count + var * n + delta ** 2 * self.count * n / total
        self.mean += delta * n / total
        self.var, self.count = m2 / total, total

    @property
    def std(self) -> float:
        return max(self.var, 1e-8) ** 0.5

    def norm(self, x):
        return (x - self.mean) / self.std

    def denorm(self, x):
        return x * self.std + self.mean

    def state(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load(self, s: dict) -> None:
        self.mean, self.var, self.count = s["mean"], s["var"], s["count"]


class Rollout:
    """Stacked rollout tensors, shape (T, M, ...)."""

    def __init__(self, **tensors) -> None:
        self.__dict__.update(tensors)


def policy_probs(logits):
    return torch.softmax(logits, -1)


def g1_step_q(belief, info, t, device):
    """G1 (guide 8): q_t of one step from the global weights *before* this step's miss update
    (call it before `belief.update`), with the product formula; 0 on crash steps, because the
    environment cancels detection when a crash happens on the same step. Returns (q, crash)."""
    q = belief.detection_probability(info["scans"], info["positions"], t)
    crash = torch.as_tensor(info["crash"], device=device)
    return torch.where(crash, torch.zeros_like(q), q).to(torch.float32), crash.float()


def g2_step_d(belief, info, t, q, crash):
    """G2 (guide 8): D_i = q_t - q_t^{-i}, (M, drones), from the same pre-update global weights as
    q (call before `belief.update`). q^{-i} removes drone i's scan; 0 on crash steps (as q)."""
    scans = np.asarray(info["scans"])
    d = []
    for i in range(scans.shape[1]):
        without = scans.copy()
        without[:, i] = False
        q_minus = belief.detection_probability(without, info["positions"], t).to(torch.float32)
        d.append(q - torch.where(crash > 0, torch.zeros_like(q_minus), q_minus))
    return torch.stack(d, -1)


def g2_rewards(team_reward, d, mask, w_team: float, w_individual: float):
    """Per-drone reward r_i = w_T r~ + w_I D_i on the steps taken, (T, M, drones)."""
    return (w_team * team_reward[..., None] + w_individual * d) * mask[..., None]


def normalise_weights(w):
    """D-011: survival weights scaled to mean 1 over the steps taken."""
    return w / w.mean()


def weighted_normalise(adv, w):
    """Advantage normalisation with per-step weights `w` (N,), shared by the drones of a step."""
    wm = (w[:, None] * adv).sum() / (w.sum() * adv.shape[1])
    wv = (w[:, None] * (adv - wm) ** 2).sum() / (w.sum() * adv.shape[1])
    return (adv - wm) / (wv.sqrt() + 1e-8)


def weighted_terms(surr, entropy, v_err2, w, total):
    """D-011: survival-weighted PPO terms for one chunk (mappo critic).

    surr, entropy: (n, drones); v_err2: (n,) squared value error; w: (n,) step weights;
    total: minibatch size. Same normalisers as the unweighted B4 terms.
    """
    denom = total * surr.shape[1]
    pi_loss = -(w[:, None] * surr).sum() / denom
    ent = (w[:, None] * entropy).sum() / denom
    if v_err2.dim() == 2:      # G2: V(s, i), mean over steps and drones (as for B5's per-drone critic)
        v_loss = (w[:, None] * v_err2).sum() / denom
    else:
        v_loss = (w * v_err2).sum() / total
    return pi_loss, ent, v_loss


class Trainer:
    """One training run."""

    def __init__(self, cfg: Config) -> None:
        later = [k for k, v in cfg.flags.items()
                 if v and k not in ("reward.expected_detection", "credit.individual",
                                    "reward.time_aligned", "credit.communication",
                                    "actor.no_drone_id", "critic.pooled", "net.size_free")]
        if later:
            raise NotImplementedError(f"flags {later} belong to increments after G3")
        self.cfg = cfg
        self.g1 = bool(cfg.flags["reward.expected_detection"])
        self.g2 = bool(cfg.flags["credit.individual"])
        self.g1t = bool(cfg.flags["reward.time_aligned"])
        self.g3 = bool(cfg.flags["credit.communication"])
        self.comm = bool(cfg.comm_action)
        self.drones = cfg.drones
        self.pooled = bool(cfg.flags["critic.pooled"])
        self.size_free = bool(cfg.flags["net.size_free"])
        self.arena = arena(cfg.size)
        self.particles = self.arena.particles(cfg.particles)   # scaled with the area (Gate S2)
        self.device = torch.device(cfg.device)
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 31]))
        if self.comm:
            actor = ActorComm                    # G3 (EXP-017): 3-drone actor with a send head
        elif self.size_free:
            actor = SizeFreeActor
        else:
            actor = IdFreeActor if cfg.flags["actor.no_drone_id"] else Actor
        self.actor = actor().to(self.device)
        if self.size_free:
            critic = SizeFreeCritic
        elif self.pooled:
            critic = PooledCritic
        elif self.g2 or self.g3:
            critic = CentralCriticID
        else:
            critic = {"mappo": CentralCritic, "shaping": CentralCritic, "ippo": LocalCritic,
                      "coma": CounterfactualQ}[cfg.method]
        self.critic = critic().to(self.device)
        params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.params = params
        self.opt = torch.optim.Adam(params, lr=cfg.lr, eps=1e-5)
        self.norm = ValueNorm()
        self.steps = 0            # budget steps: actual joint steps (B4) or survival-weighted (G1, D-012)
        self.steps_simulated = 0  # joint steps actually simulated
        self.updates = 0
        self.progress = 0.0   # budget fraction used before the current rollout
        if cfg.init_from:
            self._init_from(cfg.init_from, cfg.init_sha256)

    def _init_from(self, path, sha256) -> None:
        """EXP-012 fine-tuning: actor, critic and value normaliser of a finished run; the
        optimizer, step count and RNGs start fresh. Refuses another file or other networks."""
        from eval.provenance import file_sha256
        if file_sha256(path) != sha256:
            raise ValueError(f"{path}: sha256 differs from init_sha256 {sha256[:12]}")
        s = torch.load(path, map_location=self.device, weights_only=False)
        nets = ("actor.no_drone_id", "critic.pooled", "net.size_free")
        theirs = {k: bool((s.get("cfg") or {}).get("flags", {}).get(k)) for k in nets}
        ours = {k: bool(self.cfg.flags[k]) for k in nets}
        if theirs != ours:
            raise ValueError(f"{path}: network flags {theirs} differ from this run's {ours}")
        self.actor.load_state_dict(s["actor"])
        self.critic.load_state_dict(s["critic"])
        self.norm.load(s["norm"])
    # ---- acting --------------------------------------------------------------------
    @torch.no_grad()
    def act(self, obs):
        logits = self._chunked(self.actor, obs)
        if self.comm:
            action, logp = action_dist(logits)
            return action, logp, logits
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), logits

    def _chunked(self, module, *inputs):
        n = inputs[0].shape[0]
        return torch.cat([module(*(x[i:i + self.cfg.chunk] for x in inputs))
                          for i in range(0, n, self.cfg.chunk)])

    # ---- rollout -------------------------------------------------------------------
    def collect(self) -> Rollout:
        """One rollout of `missions` missions, until all have ended (at most 100 steps)."""
        cfg = self.cfg
        ids = sample_train_ids(self.rng, cfg.missions)
        assert_train_ids(ids)
        radios = [cfg.radios[k] for k in self.rng.integers(0, len(cfg.radios), cfg.missions)]
        env = VecSearch(ids, radios, difficulty=cfg.difficulty,
                        terminate_on_detection=not self.g1, drones=self.drones, size=cfg.size,
                        comm_action=self.comm)
        belief = ParticleBelief.from_env(env, ids, n=self.particles, device=self.device)
        data = {k: [] for k in ("obs", "state", "actions", "logp", "logits", "reward", "done",
                                "mask", "phi")}
        if self.g1:
            data.update(q=[], crash=[])
        if self.g2:
            data.update(d=[])
        if self.g3:
            data.update(c=[], gain=[])
        sends = drones_running = 0.0
        obs = env.observe()
        info_stats = {"found": 0.0, "crash": 0.0}
        while env.active.any():
            g = grids(belief, env.t)
            a_obs = actor_obs(obs, belief, g)
            c_obs = (critic_obs_pooled if self.pooled else critic_obs)(env.flight.pos, env.t,
                                                                      belief, g)
            data["phi"].append(entropy_potential(g[:, GLOBAL]))
            action, logp, logits = self.act(a_obs)
            running = env.active.copy()
            obs, reward, done, info = env.step(action.cpu().numpy())
            if self.g1:
                q, crash = g1_step_q(belief, info, env.t, self.device)
                data["q"].append(q)
                data["crash"].append(crash)
            if self.g2:
                data["d"].append(g2_step_d(belief, info, env.t, q, crash))
            if self.comm:
                sends += float(info["send"].sum())
                drones_running += float(running.sum()) * DRONES
            if self.g3:
                belief.update(info, env.t, resample=False)
                c, gain = communication_credit(self.actor, belief, info, obs, env.t,
                                               cfg.byte_cost, cfg.chunk)
                if belief.resample:
                    belief.resample_if_needed(env.t)
                data["c"].append(c.to(torch.float32))
                data["gain"].append(gain.to(torch.float32))
            else:
                belief.update(info, env.t)
            data["obs"].append(a_obs)
            data["state"].append(c_obs)
            data["actions"].append(action)
            data["logp"].append(logp)
            data["logits"].append(logits)
            data["reward"].append(torch.as_tensor(reward, device=self.device))
            data["done"].append(torch.as_tensor(done, device=self.device).float())
            data["mask"].append(torch.as_tensor(running, device=self.device).float())
        info_stats["found"] = float(env.found.mean())
        info_stats["crash"] = float(env.crashed.mean())
        info_stats["time_s"] = float(env.time.mean() * 0.5)
        info_stats["return"] = float(env.returns.mean())
        if self.g1:
            q, crash = torch.stack(data["q"]), torch.stack(data["crash"])
            mask = torch.stack(data["mask"])
            terms = expected_detection_terms(q, crash, mask, cfg.gamma, COST, self.g1t, cfg.time_cost)
            # Expected (survival-weighted) return of the G1 reward; env.returns would count
            # repeated detections because the rollout does not stop on detection.
            info_stats["return"] = float((terms["survival"] * terms["reward"]).sum(0).mean())
            info_stats["q_mean"] = float((q * mask).sum() / mask.sum())
        if self.g2:
            d = torch.stack(data["d"])
            info_stats["d_mean"] = float((d * mask[..., None]).sum() / (mask.sum() * self.drones))
        if self.comm:
            info_stats["send_rate"] = sends / max(1.0, drones_running)
            info_stats["bytes_sent"] = float(env.channel.sent.mean())
        if self.g3:
            c, gain = torch.stack(data["c"]), torch.stack(data["gain"])
            mask = torch.stack(data["mask"])
            denom = float(mask.sum()) * DRONES
            info_stats["c_mean"] = float((c * mask[..., None]).sum()) / denom
            info_stats["gain_mean"] = float((gain * mask[..., None]).sum()) / denom
            info_stats["gain_pos_frac"] = float(((gain > 0).float() * mask[..., None]).sum()) / denom
        info_stats["duplicate_rate"] = float(env.duplicate.sum() / max(1, env.searches.sum()))
        info_stats["resamples"] = len(belief.resample_log)
        phi_end = entropy_potential(grids(belief, env.t)[:, GLOBAL])
        stacked = {k: torch.stack(v) for k, v in data.items()}
        return Rollout(phi_end=phi_end, stats=info_stats, **stacked)

    # ---- learning targets ------------------------------------------------------------
    @torch.no_grad()
    def targets(self, r: Rollout) -> None:
        """Compute advantages (T, M, drones) and value targets for the configured method."""
        cfg = self.cfg
        T, M = r.mask.shape
        nd = self.drones                       # team size of this run (3 by default)
        reward = r.reward
        done_after = r.done
        discount = torch.full_like(reward, cfg.gamma)
        r.weight = None
        if self.g1:
            # r~ = q - c (crash: -c - 1), discount gamma (1 - q); done = crash or timeout only.
            terms = expected_detection_terms(r.q, r.crash, r.mask, cfg.gamma, COST, self.g1t,
                                             cfg.time_cost)
            reward, discount = terms["reward"], terms["discount"]
            r.weight = terms["survival"]            # D-011: survival weight of each step
        if cfg.method == "shaping":
            phi_next = torch.cat([r.phi[1:], r.phi_end[None]])
            f = shaping(r.phi, phi_next, done_after, cfg.gamma, cfg.shaping_mask_terminal)
            reward = reward + cfg.shaping_coef * f * r.mask
        if self.g2 or self.g3:
            # Per-drone reward r_i = w_T r~ + w_I D_i (G2) or w_T r~ + w_C C_i (G3, EXP-017);
            # shared G1 discount; V(s, i) (D-015).
            if self.g2:
                rew = g2_rewards(reward, r.d, r.mask, cfg.credit_w_team, cfg.credit_w_individual)
            else:
                rew = g2_rewards(reward, r.c, r.mask, cfg.credit_w_team,
                                 cfg.credit_w_communication)
            v = self.norm.denorm(self._chunked(self.critic, r.state.flatten(0, 1)).view(T, M, nd))
            adv, ret = gae(rew, torch.cat([v, torch.zeros_like(v[:1])]),
                           discount[..., None].expand(T, M, nd),
                           done_after[..., None].expand(T, M, nd), cfg.lam,
                           r.mask[..., None].expand(T, M, nd))
            r.adv, r.ret, r.old_value = adv, ret, v
        elif cfg.method in ("mappo", "shaping"):
            v = self.norm.denorm(self._chunked(self.critic, r.state.flatten(0, 1)).view(T, M))
            adv, ret = gae(reward, torch.cat([v, torch.zeros_like(v[:1])]), discount, done_after,
                           cfg.lam, r.mask)
            r.adv = adv[..., None].expand(T, M, nd)
            r.ret, r.old_value = ret, v
        elif cfg.method == "ippo":
            v = self.norm.denorm(self._chunked(self.critic, r.obs.flatten(0, 1)).view(T, M, nd))
            rew = reward[..., None].expand(T, M, nd)
            adv, ret = gae(rew, torch.cat([v, torch.zeros_like(v[:1])]),
                           discount[..., None].expand(T, M, nd),
                           done_after[..., None].expand(T, M, nd), cfg.lam,
                           r.mask[..., None].expand(T, M, nd))
            r.adv, r.ret, r.old_value = adv, ret, v
        else:  # coma: counterfactual baseline by marginalizing the own action
            q = self.norm.denorm(self._chunked(self.critic, r.state.flatten(0, 1),
                                               r.actions.flatten(0, 1)).view(T, M, nd, ACTIONS))
            taken = q.gather(-1, r.actions[..., None]).squeeze(-1)
            baseline = (policy_probs(r.logits) * q).sum(-1)
            rew = reward[..., None].expand(T, M, nd)
            _, ret = gae(rew, torch.cat([taken, torch.zeros_like(taken[:1])]),
                         discount[..., None].expand(T, M, nd),
                         done_after[..., None].expand(T, M, nd), cfg.lam,
                         r.mask[..., None].expand(T, M, nd))
            # D-006 (OQ-16 amended): lambda-return minus the per-drone counterfactual baseline,
            # so the advantage carries the observed reward, not only the learned Q.
            r.adv, r.ret, r.old_value = ret - baseline, ret, taken

    @staticmethod
    def _grad_norm(module) -> float:
        """L2 norm of the module's gradients (before clipping; logging only)."""
        grads = [p.grad.flatten() for p in module.parameters() if p.grad is not None]
        return float(torch.cat(grads).norm()) if grads else 0.0

    # ---- update ---------------------------------------------------------------------
    def update(self, r: Rollout) -> dict:
        """PPO epochs on one rollout. Gradients are accumulated over chunks of the batch."""
        cfg = self.cfg
        T, M = r.mask.shape
        nd = self.drones                       # team size of this run (3 by default)
        frac = min(1.0, self.progress)
        for group in self.opt.param_groups:
            group["lr"] = cfg.lr * (1.0 - frac)
        ent_coef = cfg.entropy_start + (cfg.entropy_end - cfg.entropy_start) * frac
        alive = r.mask.flatten() > 0                                # (T*M,)
        idx_all = alive.nonzero().squeeze(-1)
        adv = r.adv.flatten(0, 1)[idx_all]                          # (N, D)
        adv_stats = (float(adv.mean()), float(adv.std(unbiased=False)))
        w = None
        if getattr(r, "weight", None) is not None:
            # D-011: survival weights, normalised to mean 1 over the steps taken; the advantage
            # normalisation uses the same weights.
            w = normalise_weights(r.weight.flatten()[idx_all])
            adv = weighted_normalise(adv, w)
        else:
            # Advantage normalization over the whole rollout batch, once per rollout (OQ-2).
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        per_drone = r.ret.dim() == 3
        ret = r.ret.flatten(0, 1)[idx_all]
        self.norm.update(ret)
        ret_n = self.norm.norm(ret)
        obs, state = r.obs.flatten(0, 1), r.state.flatten(0, 1)
        act, old_logp = r.actions.flatten(0, 1)[idx_all], r.logp.flatten(0, 1)[idx_all]
        n = len(idx_all)
        diag = {"kl": [], "clipfrac": [], "entropy": [], "pi_loss": [], "v_loss": [], "grad": [],
                "grad_actor": [], "grad_critic": [], "clipped": []}
        batch = torch.arange(n, device=self.device)
        for _ in range(cfg.epochs):
            order = torch.randperm(n, device=self.device)
            for mb in order.chunk(cfg.minibatches):
                total = len(mb)
                self.opt.zero_grad()
                kl_sum = clip_sum = ent_sum = pi_sum = v_sum = 0.0
                for part in mb.split(cfg.chunk):
                    where = idx_all[part]
                    logits = self.actor(obs[where])
                    if self.comm:
                        logp, entropy = action_dist(logits, act[part])
                    else:
                        dist = torch.distributions.Categorical(logits=logits)
                        logp = dist.log_prob(act[part])
                    logratio = logp - old_logp[part]
                    ratio = logratio.exp()
                    a = adv[part]
                    surr = torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a)
                    if not self.comm:
                        entropy = dist.entropy()
                    # Sums over drones and steps, divided by the size of the whole minibatch.
                    denom = total * nd
                    if w is None:
                        pi_loss = -surr.sum() / denom
                        ent = entropy.sum() / denom
                    if cfg.method in ("mappo", "shaping"):
                        v = self.critic(state[where])
                        if w is None:
                            v_loss = ((v - ret_n[part]) ** 2).sum() / total
                        else:
                            pi_loss, ent, v_loss = weighted_terms(
                                surr, entropy, (v - ret_n[part]) ** 2, w[part], total)
                    elif cfg.method == "ippo":
                        v = self.critic(obs[where])
                        v_loss = ((v - ret_n[part]) ** 2).sum() / denom
                    else:
                        q = self.critic(state[where], act[part])
                        taken = q.gather(-1, act[part][..., None]).squeeze(-1)
                        v_loss = ((taken - ret_n[part]) ** 2).sum() / denom
                    loss = pi_loss + cfg.value_coef * v_loss - ent_coef * ent
                    loss.backward()
                    with torch.no_grad():
                        kl_sum += float(((ratio - 1) - logratio).sum())
                        clip_sum += float(((ratio - 1).abs() > cfg.clip).float().sum())
                        ent_sum += float(entropy.sum())
                        pi_sum += float(pi_loss)
                        v_sum += float(v_loss)
                if self.updates < cfg.actor_freeze_updates:
                    for p in self.actor.parameters():      # EXP-012 critic-only warm-up
                        p.grad = None
                diag["grad_actor"].append(self._grad_norm(self.actor))
                diag["grad_critic"].append(self._grad_norm(self.critic))
                grad = nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm)
                diag["clipped"].append(float(grad) > cfg.max_grad_norm)
                self.opt.step()
                diag["kl"].append(kl_sum / (total * nd))
                diag["clipfrac"].append(clip_sum / (total * nd))
                diag["entropy"].append(ent_sum / (total * nd))
                diag["pi_loss"].append(pi_sum)
                diag["v_loss"].append(v_sum)
                diag["grad"].append(float(grad))
        old = r.old_value.flatten(0, 1)[idx_all]
        var = ret.var(unbiased=False)
        ev = float(1 - (ret - old).var(unbiased=False) / var) if float(var) > 0 else float("nan")
        self.updates += 1
        return {"kl": float(np.mean(diag["kl"])), "kl_last": diag["kl"][-1],
                "clipfrac": float(np.mean(diag["clipfrac"])),
                "entropy": float(np.mean(diag["entropy"])), "pi_loss": float(np.mean(diag["pi_loss"])),
                "v_loss": float(np.mean(diag["v_loss"])), "grad_norm": float(np.mean(diag["grad"])),
                "grad_actor": float(np.mean(diag["grad_actor"])),
                "grad_critic": float(np.mean(diag["grad_critic"])),
                "clipped_frac": float(np.mean(diag["clipped"])),
                "explained_variance": ev, "adv_mean": adv_stats[0], "adv_std": adv_stats[1],
                "lr": cfg.lr * (1 - frac), "ent_coef": ent_coef, "samples": n,
                "ret_mean": float(ret.mean()), "ret_std": float(ret.std(unbiased=False)),
                "adv_per_drone": per_drone}

    # ---- loop ------------------------------------------------------------------------
    def train(self, callback=None) -> list:
        """Run updates until the step budget is used. Returns one log row per update."""
        rows = []
        while self.steps < self.cfg.budget:
            t0 = time.perf_counter()
            self.progress = self.steps / self.cfg.budget
            r = self.collect()
            t1 = time.perf_counter()
            simulated = int(r.mask.sum())
            self.steps_simulated += simulated
            if self.g1:
                # D-012: the budget counts survival-weighted steps (expected steps under real
                # termination), kept as a float so no fraction is lost between rollouts.
                self.steps += float((expected_detection_terms(
                    r.q, r.crash, r.mask, self.cfg.gamma, COST)["survival"] * r.mask).sum())
            else:
                self.steps += simulated
            self.targets(r)
            d = self.update(r)
            row = {"update": self.updates, "steps": self.steps, **r.stats, **d,
                   **({"steps_simulated": self.steps_simulated} if self.g1 else {}),
                   "t_rollout": t1 - t0, "t_update": time.perf_counter() - t1}
            rows.append(row)
            if callback is not None:
                callback(self, row)
        return rows

    def save(self, path) -> None:
        """Everything needed for an exact resume: weights, optimizer, ValueNorm, all RNGs.

        The belief and environment RNGs are re-seeded from the mission ids at every rollout, so
        the only streams that carry over are the numpy `rng` and the torch global generators.
        """
        state = {"cfg": asdict(self.cfg), "actor": self.actor.state_dict(),
                 "critic": self.critic.state_dict(), "opt": self.opt.state_dict(),
                 "norm": self.norm.state(), "steps": self.steps, "updates": self.updates,
                 "steps_simulated": self.steps_simulated,
                 "progress": self.progress,
                 "rng": self.rng.bit_generator.state, "torch_rng": torch.get_rng_state()}
        if self.device.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state(self.device)
        atomic_save(state, path)

    def load(self, path) -> None:
        s = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(s["actor"])
        self.critic.load_state_dict(s["critic"])
        self.opt.load_state_dict(s["opt"])
        self.norm.load(s["norm"])
        self.steps, self.updates = s["steps"], s["updates"]
        self.steps_simulated = s.get("steps_simulated", self.steps)
        self.progress = s.get("progress", self.steps / self.cfg.budget)
        self.rng.bit_generator.state = s["rng"]
        torch.set_rng_state(s["torch_rng"].cpu())
        if self.device.type == "cuda":
            if "cuda_rng" in s:
                torch.cuda.set_rng_state(s["cuda_rng"].cpu(), self.device)
            else:
                warnings.warn("checkpoint has no CUDA RNG state; resume is not bit-exact on GPU")


class ActorPolicy:
    """Evaluation policy: the actor on its own belief, usable with eval.run_matrix.

    Local beliefs come from each drone's own scans and delivered records only.
    """

    def __init__(self, actor, n: int, particles: int = 2048, device="cpu", greedy: bool = True,
                 seed: int = 0, comm: str = "policy") -> None:
        if comm not in ("policy", "always", "never", "on_new"):
            raise ValueError(comm)
        self.comm = comm
        self.rule = None
        if comm == "on_new":   # EXP-018 hand-written rule (baselines/send_rules.py)
            from baselines.send_rules import SendRule
            self.rule = SendRule(n, "on_new")
        self.actor, self.n, self.particles = actor, n, particles
        self.device, self.greedy = torch.device(device), greedy
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.belief = None

    @torch.no_grad()
    def __call__(self, env):
        if self.belief is None:
            # from_env uses the ASSUMED model (difficulty.belief), so mismatch variants work.
            self.belief = ParticleBelief.from_env(env, n=self.particles, device=self.device)
        logits = self.actor(actor_obs(env.observe(), self.belief))
        comm_logits = None
        if logits.shape[-1] > ACTIONS:   # G3 actor: move/scan head, then silent/send head
            logits, comm_logits = logits[..., :ACTIONS], logits[..., ACTIONS:]
        move = self._choose(logits)
        if not getattr(env, "comm_action", False):
            return move
        if self.comm == "always":
            send = np.ones_like(move)
        elif self.comm == "never":
            send = np.zeros_like(move)
        elif self.rule is not None:
            send = self.rule.decide(env)
        elif comm_logits is None:
            raise ValueError("comm='policy' needs an actor with a send head")
        else:
            send = self._choose(comm_logits)
        return np.stack([move, send], -1)

    def _choose(self, logits):
        if self.greedy:
            return logits.argmax(-1).cpu().numpy()
        probs = torch.softmax(logits, -1)
        flat = torch.multinomial(probs.flatten(0, 1), 1, generator=self.gen)
        return flat.view(logits.shape[:2]).cpu().numpy()

    def update(self, env, info) -> None:
        self.belief.update(info, env.t)
        if self.rule is not None:
            self.rule.observe(info)
