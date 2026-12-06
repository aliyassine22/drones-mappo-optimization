"""G3 (EXP-012): send/silent action and counterfactual communication credit (guide 8)."""

import numpy as np
import pytest
import torch

from algos.comm_credit import MOVES, STEP_METRES, communication_credit, message_deltas, utilities
from algos.critics import Actor, ActorComm, action_dist
from algos.mappo import ActorPolicy, Config, Trainer
from belief.particles import ParticleBelief
from sim.constants import DIRECTIONS, DRONES, GRID, CELL
from sim.env_core import VecSearch
from sim.radio import Delivered, DeliveredReports

IDS = list(range(20_000_000, 20_000_012))
G3 = {"reward.expected_detection": True, "reward.time_aligned": True, "credit.communication": True}


def _env(radio="reliable", difficulty="private", comm=False, n=len(IDS)):
    return VecSearch(IDS[:n], [radio] * n, difficulty=difficulty, comm_action=comm)


# ---- environment -----------------------------------------------------------------------------
@pytest.mark.parametrize("difficulty", ["standard", "private"])
@pytest.mark.parametrize("radio", ["reliable", "burst5", "off"])
def test_always_send_equals_no_comm_action(difficulty, radio):
    a, b = _env(radio, difficulty), _env(radio, difficulty, comm=True)
    rng = np.random.default_rng(0)
    for _ in range(100):
        move = rng.integers(0, 9, (len(IDS), DRONES))
        oa, ra, da, ia = a.step(move)
        ob, rb, db, ib = b.step(np.stack([move, np.ones_like(move)], -1))
        np.testing.assert_array_equal(ra, rb)
        np.testing.assert_array_equal(da, db)
        for k in oa:
            if k != "reports":
                np.testing.assert_array_equal(oa[k], ob[k])
            else:
                np.testing.assert_array_equal(np.isnan(oa[k]), np.isnan(ob[k]))
        np.testing.assert_array_equal(a.channel.sent, b.channel.sent)
        np.testing.assert_array_equal(a.channel.received, b.channel.received)
        if not a.active.any():
            break


def test_silent_drone_delivers_nothing_and_costs_nothing():
    env = _env(comm=True)
    rng = np.random.default_rng(1)
    silent = 1
    for _ in range(30):
        move = rng.integers(0, 9, (len(IDS), DRONES))
        send = np.ones_like(move)
        send[:, silent] = 0
        _, _, _, info = env.step(np.stack([move, send], -1))
        assert not (info["delivered"].src == silent).any()
        assert not (info["delivered_reports"].src == silent).any()
        assert (info["bytes_attempted"][:, silent] == 0).all()
        assert not info["send"][:, silent].any()
    # nobody holds the silent drone's report, and its records never reached a teammate
    assert not env.channel.report_known[:, [0, 2], silent].any()
    assert (env.channel.watermark[:, silent] == 0).all()


def test_comm_action_rejects_plain_actions():
    env = _env(comm=True)
    with pytest.raises(ValueError, match="comm_action"):
        env.step(np.zeros((len(IDS), DRONES), int))


# ---- actor -----------------------------------------------------------------------------------
def test_comm_actor_reads_the_same_local_observation_and_sums_heads():
    torch.manual_seed(0)
    actor = ActorComm()
    assert actor.trunk.conv[0].in_channels == Actor().trunk.conv[0].in_channels
    obs = torch.rand(5, DRONES, actor.trunk.conv[0].in_channels, GRID, GRID)
    logits = actor(obs)
    assert logits.shape == (5, DRONES, 11)
    a, logp = action_dist(logits)
    lp, ent = action_dist(logits, a)
    torch.testing.assert_close(lp, logp)
    move = torch.distributions.Categorical(logits=logits[..., :9])
    comm = torch.distributions.Categorical(logits=logits[..., 9:])
    torch.testing.assert_close(ent, move.entropy() + comm.entropy())


def test_policy_controls_override_the_send_head():
    env = _env(comm=True, n=4)
    for rule, expect in (("always", 1), ("never", 0)):
        pol = ActorPolicy(ActorComm(), 4, particles=64, comm=rule)
        act = pol(env)
        assert act.shape == (4, DRONES, 2) and (act[..., 1] == expect).all()


# ---- credit ----------------------------------------------------------------------------------
def _step_with_belief(radio="reliable", steps=1, seed=0, send_rule=None, n=len(IDS)):
    env = _env(radio, comm=True, n=n)
    belief = ParticleBelief.from_env(env, n=256)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        move = rng.integers(0, 9, (n, DRONES))
        send = np.ones_like(move) if send_rule is None else send_rule(move)
        obs, _, _, info = env.step(np.stack([move, send], -1))
        belief.update(info, env.t, resample=False)
    return env, belief, obs, info


def test_no_delivery_costs_only_bytes():
    env, belief, obs, info = _step_with_belief("off")
    c, gain = communication_credit(ActorComm(), belief, info, obs, env.t, byte_cost=1e-5)
    assert (gain == 0).all()
    expect = -1e-5 * torch.as_tensor(info["bytes_attempted"], dtype=c.dtype)
    torch.testing.assert_close(c, expect)
    assert (info["bytes_attempted"] > 0).all()


class _Constant(torch.nn.Module):
    """A policy that ignores its input."""

    def forward(self, obs):
        return torch.zeros(obs.shape[0], DRONES, 11) + torch.arange(11.0)


def test_ignored_message_gives_zero_contribution():
    env, belief, obs, info = _step_with_belief("reliable")
    assert len(info["delivered_reports"].mission) > 0
    c, gain = communication_credit(_Constant(), belief, info, obs, env.t, byte_cost=0.0)
    assert torch.allclose(gain, torch.zeros_like(gain), atol=1e-7)


class _Greedy(torch.nn.Module):
    """Moves toward the local-belief mass around the position after each action."""

    def forward(self, obs):
        b = obs.shape[0]
        local, pos = obs[:, :, 0], obs[:, :, 1]                         # (B, D, 14, 14)
        flat = pos.flatten(-2).argmax(-1)
        xy = torch.stack([flat % GRID, flat // GRID], -1).float() * CELL + CELL / 2
        step = torch.as_tensor(DIRECTIONS * STEP_METRES * 2, dtype=torch.float32)
        tgt = torch.clamp(((xy[:, :, None] + step) / CELL).long(), 0, GRID - 1)  # (B, D, 9, 2)
        mass = local.flatten(-2).gather(-1, (tgt[..., 0] + GRID * tgt[..., 1]))
        return torch.cat([200 * mass, torch.zeros(b, DRONES, 2)], -1)


def test_useful_messages_get_positive_credit_on_average():
    # Private missions: drones fly north in silence for 8 steps (into the report area, where the
    # global belief has mass), then all send once over a reliable radio. Each receiver gets the
    # other reports, which pull its belief toward the global one (which holds all three).
    n = 12
    env = _env("reliable", comm=True, n=n)
    belief = ParticleBelief.from_env(env, n=512)
    north = np.full((n, DRONES), 2)
    for k in range(9):
        send = np.full((n, DRONES), int(k == 8))
        obs, _, _, info = env.step(np.stack([north, send], -1))
        belief.update(info, env.t, resample=False)
    assert len(info["delivered_reports"].mission) == n * DRONES * (DRONES - 1)
    _, gain = communication_credit(_Greedy(), belief, info, obs, env.t, byte_cost=0.0)
    nonzero = gain[gain != 0]
    assert len(nonzero) > n
    assert float(gain.mean()) > 0
    assert float((nonzero > 0).float().mean()) > 0.5


def test_counterfactual_removal_is_exact():
    """Weights without src's packet equal a belief that never received that packet."""
    env = _env("reliable", comm=True, n=6)
    full = ParticleBelief.from_env(env, n=256)
    part = ParticleBelief.from_env(env, n=256)
    rng = np.random.default_rng(3)
    src, dst = 0, 2
    for t in range(4):
        move = rng.integers(0, 9, (6, DRONES))
        move[:, :] = 8                                    # everyone scans: records to deliver
        _, _, _, info = env.step(np.stack([move, np.ones_like(move)], -1))
        full.update(info, env.t, resample=False)
        d, r = info["delivered"], info["delivered_reports"]
        keep = ~((d.src == src) & (d.dst == dst))
        keep_r = ~((r.src == src) & (r.dst == dst))
        cut = dict(info, delivered=Delivered(*(getattr(d, k)[keep] for k in
                                                ("mission", "dst", "src", "cell", "stamp"))),
                   delivered_reports=DeliveredReports(*(getattr(r, k)[keep_r] for k in
                                                        ("mission", "dst", "src"))))
        if t < 3:   # earlier steps: both beliefs see everything
            part.update(info, env.t, resample=False)
        else:       # last step: `part` misses src's packet to dst
            part.update(cut, env.t, resample=False)
    m, s, j, delta = message_deltas(full, info)
    sel = (s == src) & (j == dst)
    assert sel.any()
    for k in torch.nonzero(sel).flatten().tolist():
        lw = full.logw[m[k], 1 + dst] - delta[k]
        torch.testing.assert_close(torch.softmax(lw, -1),
                                   part.weights()[m[k], 1 + dst], atol=1e-6, rtol=1e-5)


def test_utility_shape_and_range():
    env, belief, obs, info = _step_with_belief("reliable", n=3)
    u = utilities(belief, info["positions"], env.t)
    assert u.shape == (3, DRONES, MOVES)
    assert (u >= 0).all() and (u <= 0.75 + 1e-6).all()


# ---- training wiring -------------------------------------------------------------------------
def small(**kw):
    base = dict(device="cpu", missions=6, particles=128, budget=600, minibatches=2, epochs=2,
                lr=1e-3, chunk=256, gamma=1.0, difficulty="private")
    base.update(kw)
    return Config(**base)


def test_config_rules():
    with pytest.raises(ValueError, match="comm_action"):
        Config(flags=G3)
    with pytest.raises(ValueError, match="mappo"):
        Config(method="ippo", comm_action=True)
    with pytest.raises(ValueError, match="G2"):
        Config(comm_action=True, flags={**G3, "credit.individual": True})


@pytest.mark.parametrize("arm", ["g3a", "g3"])
def test_short_training_runs_and_logs(arm):
    torch.set_num_threads(1)
    flags = dict(G3) if arm == "g3" else {"reward.expected_detection": True,
                                          "reward.time_aligned": True}
    t = Trainer(small(comm_action=True, flags=flags))
    rows = t.train()
    assert rows and all(np.isfinite(r["kl"]) for r in rows)
    assert 0 <= rows[0]["send_rate"] <= 1
    if arm == "g3":
        assert "c_mean" in rows[0] and np.isfinite(rows[0]["c_mean"])
        assert t.critic.per_drone


# ---- QA EXP-012 follow-ups (note 1) ------------------------------------------------------------
from sim.constants import DETECTION_PROBABILITY, SIZE  # noqa: E402
from belief.particles import GLOBAL  # noqa: E402


def _cut(info, src, dst):
    d, r = info["delivered"], info["delivered_reports"]
    keep = ~((d.src == src) & (d.dst == dst))
    keep_r = ~((r.src == src) & (r.dst == dst))
    return dict(info, delivered=Delivered(*(getattr(d, k)[keep] for k in ("mission", "dst", "src", "cell", "stamp"))),
                delivered_reports=DeliveredReports(*(getattr(r, k)[keep_r] for k in ("mission", "dst", "src"))))


@pytest.mark.parametrize("radio,steps,rule", [("reliable", 1, "all"), ("reliable", 7, "late"),
                                              ("burst25", 12, "random")])
def test_credit_matches_brute_force_replay(radio, steps, rule):
    """End-to-end: replay the mission without one packet and recompute the credit from scratch."""
    torch.manual_seed(1)
    actor = ActorComm()
    for p in actor.head.parameters():
        torch.nn.init.normal_(p, 0, 1.0)
    actor.eval()
    ids, n = list(range(20_000_100, 20_000_106)), 6
    rng = np.random.default_rng(7)
    moves = [rng.integers(0, 9, (n, DRONES)) for _ in range(steps)]
    sends = [np.ones((n, DRONES), int) if rule == "all" else
             np.full((n, DRONES), int(k == steps - 1)) if rule == "late" else rng.integers(0, 2, (n, DRONES))
             for k in range(steps)]

    def replay(cut=None):
        env = VecSearch(ids, [radio] * n, difficulty="private", comm_action=True)
        b = ParticleBelief.from_env(env, n=256)
        for k in range(steps):
            obs, _, _, info = env.step(np.stack([moves[k], sends[k]], -1))
            last = k == steps - 1
            b.update(_cut(info, *cut) if (cut and last) else info, env.t, resample=not last)
        return env, b, obs, info

    env, b, obs, info = replay()
    c, gain = communication_credit(actor, b, info, obs, env.t, byte_cost=1e-5)
    from belief.render import actor_obs
    with torch.no_grad():
        p_with = torch.softmax(actor(actor_obs(obs, b))[..., :9], -1)
    w, xp = b.weights()[:, GLOBAL], b.positions(env.t + 1)[:, GLOBAL]
    pos = torch.as_tensor(info["positions"][..., :2], dtype=w.dtype)
    u = torch.zeros(n, DRONES, 9, dtype=w.dtype)
    for a in range(9):
        z = torch.clamp(pos + torch.as_tensor(DIRECTIONS[a] * 1.7, dtype=w.dtype), 0, SIZE)
        d2 = ((xp[:, None] - z[:, :, None]) ** 2).sum(-1)
        u[..., a] = DETECTION_PROBABILITY * (w[:, None] * (d2 <= b.radius ** 2)).sum(-1)
    brute = torch.zeros(n, DRONES, dtype=w.dtype)
    for i in range(DRONES):
        for j in range(DRONES):
            if i != j:
                _, bc, _, _ = replay((i, j))
                with torch.no_grad():
                    p_wo = torch.softmax(actor(actor_obs(obs, bc))[..., :9], -1)
                brute[:, i] += ((p_with[:, j] - p_wo[:, j]) * u[:, j]).sum(-1)
    torch.testing.assert_close(gain, brute, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(c - gain, -1e-5 * torch.as_tensor(info["bytes_attempted"], dtype=w.dtype))


def test_silent_drone_adds_no_reported_bytes():
    env = _env(comm=True)
    move = np.full((len(IDS), DRONES), 8)
    send = np.zeros_like(move)
    send[:, 0] = 1
    env.step(np.stack([move, send], -1))
    sent_one = env.channel.sent.copy()
    env2 = _env(comm=True)
    send2 = np.zeros_like(move)
    env2.step(np.stack([move, send2], -1))
    assert (env2.channel.sent == 0).all() and (sent_one > 0).all()


def test_g3_reward_is_team_plus_weighted_credit():
    from algos.mappo import g2_rewards
    team = torch.tensor([[0.5, -1.0]])
    c = torch.tensor([[[0.2, -0.1, 0.0], [0.4, 0.0, -0.3]]])
    mask = torch.ones(1, 2)
    r = g2_rewards(team, c, mask, 1.0, 0.5)
    torch.testing.assert_close(r, team[..., None] + 0.5 * c)
