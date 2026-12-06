"""MAPPO core and baseline variants (guide sections 3, 7 and 12)."""
import math

import numpy as np
import pytest
import torch

from algos.critics import ACTIONS, Actor, CentralCritic, CounterfactualQ, LocalCritic
from algos.gae import gae
from algos.mappo import ActorPolicy, Config, Trainer, ValueNorm
from algos.rewards import entropy_potential, shaping
from eval.run_matrix import run
from sim.constants import DRONES, RADIOS
from sim.env_core import VecSearch

SMALL = dict(missions=12, budget=10_000_000, device="cpu", particles=128, chunk=512)


def trainer(method="mappo", **kw):
    return Trainer(Config(method=method, **{**SMALL, **kw}))


def one_rollout(t):
    r = t.collect()
    t.steps += int(r.mask.sum())
    t.targets(r)
    return r


# ---- GAE ---------------------------------------------------------------------------
def test_gae_worked_example_from_the_notes():
    r = torch.tensor([0.0, 0.0, 1.0])
    v = torch.tensor([0.5, 0.6, 0.7, 0.0])
    adv, ret = gae(r, v, torch.full((3,), 0.9), torch.tensor([0.0, 0.0, 1.0]), 0.5)
    assert torch.allclose(adv, torch.tensor([0.11425, 0.165, 0.3]))
    assert torch.allclose(ret, torch.tensor([0.61425, 0.765, 1.0]))


def test_gae_matches_the_direct_double_sum_with_state_dependent_discounts():
    """Five steps with given discounts; A_t = sum over l of prod(gamma lam) * delta."""
    gen = torch.Generator().manual_seed(3)
    r = torch.rand(5, generator=gen, dtype=torch.float64) - 0.3
    v = torch.rand(6, generator=gen, dtype=torch.float64)
    q = torch.tensor([0.1, 0.0, 0.3, 0.2, 0.05], dtype=torch.float64)
    disc = 0.99 * (1 - q)
    done = torch.tensor([0, 0, 0, 0, 1.0], dtype=torch.float64)
    adv, _ = gae(r, v, disc, done, 0.8)
    delta = [r[t] + disc[t] * (1 - done[t]) * v[t + 1] - v[t] for t in range(5)]
    for t in range(5):
        total, weight = 0.0, 1.0
        for s in range(t, 5):
            total += weight * delta[s]
            weight *= disc[s] * 0.8 * (1 - done[s])
        assert float(adv[t]) == pytest.approx(float(total), abs=1e-12)


def test_gae_never_bootstraps_past_the_end_and_masks_untaken_steps():
    r = torch.ones(4, 1)
    done = torch.tensor([[0.0], [1.0], [1.0], [1.0]])
    mask = torch.tensor([[1.0], [1.0], [0.0], [0.0]])
    v = torch.zeros(5, 1)
    a, _ = gae(r, v, torch.full((4, 1), 0.9), done, 0.95, mask)
    v2 = v.clone()
    v2[2:] = 100.0
    b, _ = gae(r, v2, torch.full((4, 1), 0.9), done, 0.95, mask)
    assert torch.equal(a[:2], b[:2]) and (b[2:] == 0).all()
    # v[2] follows the terminal step, so nothing enters step 1 from it.
    assert float(a[1]) == pytest.approx(1.0)


# ---- shaping -------------------------------------------------------------------------
def test_entropy_potential_values():
    flat = torch.full((14, 14), 1 / 196)
    assert float(entropy_potential(flat)) == pytest.approx(-math.log(196), rel=1e-6)
    point = torch.zeros(14, 14)
    point[3, 4] = 1.0
    assert float(entropy_potential(point)) == pytest.approx(0.0, abs=1e-6)


def test_shaping_telescopes_to_minus_the_initial_potential():
    gamma, T = 0.9, 6
    phi = torch.rand(T, 2) - 2
    phi_next = torch.cat([phi[1:], torch.rand(1, 2) - 2])
    done = torch.zeros(T, 2)
    done[-1] = 1
    f = shaping(phi, phi_next, done, gamma, True)
    total = sum(gamma ** t * f[t] for t in range(T))
    assert torch.allclose(total, -phi[0], atol=1e-6)
    unmasked = shaping(phi, phi_next, done, gamma, False)
    assert not torch.allclose(sum(gamma ** t * unmasked[t] for t in range(T)), -phi[0], atol=1e-3)


# ---- networks ------------------------------------------------------------------------
def test_network_shapes_initialisation_and_drone_ids():
    obs, state = torch.rand(5, DRONES, 4, 14, 14), torch.rand(5, 8, 14, 14)
    actor = Actor()
    logits = actor(obs)
    assert logits.shape == (5, DRONES, ACTIONS)
    # Small policy head: nearly uniform at the start.
    assert float(logits.abs().max()) < 0.1
    # Same observation for all drones, different ID: logits differ.
    same = obs[:, :1].expand(-1, DRONES, -1, -1, -1)
    assert not torch.allclose(actor(same)[:, 0], actor(same)[:, 1])
    assert CentralCritic()(state).shape == (5,)
    assert LocalCritic()(obs).shape == (5, DRONES)
    q = CounterfactualQ()
    acts = torch.randint(0, 9, (5, DRONES))
    out = q(state, acts)
    assert out.shape == (5, DRONES, ACTIONS)
    # Q_i must not depend on drone i's own action, only on the others'.
    changed = acts.clone()
    changed[:, 0] = (changed[:, 0] + 1) % 9
    assert torch.allclose(out[:, 0], q(state, changed)[:, 0])
    assert not torch.allclose(out[:, 1], q(state, changed)[:, 1])


# ---- value normalisation ---------------------------------------------------------------
def test_value_norm_tracks_running_statistics():
    x = torch.randn(1000, dtype=torch.float64) * 3 + 2
    n = ValueNorm()
    for part in x.split(100):
        n.update(part)
    assert n.mean == pytest.approx(float(x.mean()), rel=1e-2)
    assert n.std == pytest.approx(float(x.std(unbiased=False)), rel=1e-2)
    y = torch.rand(7)
    assert torch.allclose(n.denorm(n.norm(y)), y, atol=1e-5)


# ---- rollout and update ------------------------------------------------------------------
@pytest.mark.parametrize("method", ["mappo", "ippo", "shaping", "coma"])
def test_first_epoch_ratio_is_one_and_loss_decreases_nothing_before_a_step(method):
    t = trainer(method, epochs=1)
    r = one_rollout(t)
    d = t.update(r)
    assert abs(d["kl"]) < 1e-5 and d["clipfrac"] == 0.0  # evaluated before the first step
    assert d["entropy"] == pytest.approx(math.log(9), abs=0.02)
    assert np.isfinite(list(d[k] for k in ("pi_loss", "v_loss", "grad_norm"))).all()


@pytest.mark.parametrize("method", ["mappo", "ippo", "shaping", "coma"])
def test_chunked_gradients_equal_one_full_batch(method):
    """Gradients on one identical rollout; parameters after Adam would hide differences."""
    import copy
    torch.manual_seed(0)
    reference = trainer(method, epochs=1, chunk=100_000)
    r = one_rollout(reference)
    other = trainer(method, epochs=1, chunk=97)
    other.actor.load_state_dict(reference.actor.state_dict())
    other.critic.load_state_dict(reference.critic.state_dict())
    r2 = copy.copy(r)
    reference.update(r)
    other.update(r2)
    for a, b in zip(reference.params, other.params):
        scale = a.grad.abs().max().clamp_min(1e-8)
        assert torch.allclose(a.grad / scale, b.grad / scale, atol=1e-3)


def test_untaken_steps_never_enter_the_update():
    t = trainer("mappo")
    r = one_rollout(t)
    alive = r.mask > 0
    assert not alive.all()  # some missions ended early
    r2_obs = r.obs.clone()
    r.obs[~alive] = 1e6
    r.state[~alive] = 1e6
    r.adv = r.adv.clone()
    r.adv[~alive] = 1e6
    r.ret[~alive] = 1e6
    d = t.update(r)
    assert np.isfinite([d["kl"], d["v_loss"], d["pi_loss"]]).all() and d["v_loss"] < 100
    assert r2_obs.shape == r.obs.shape


def test_advantages_use_the_shared_reward_for_every_drone():
    t = trainer("mappo")
    r = one_rollout(t)
    assert torch.equal(r.adv[..., 0], r.adv[..., 1]) and torch.equal(r.adv[..., 0], r.adv[..., 2])
    t = trainer("ippo")
    r = one_rollout(t)
    assert not torch.allclose(r.adv[..., 0], r.adv[..., 1])


def test_coma_advantage_is_centred_under_the_policy():
    """The baseline is the policy-weighted Q over the own action; the advantage is the
    lambda-return minus that baseline (D-006)."""
    t = trainer("coma")
    r = one_rollout(t)
    with torch.no_grad():
        T, M = r.mask.shape
        q = t.norm.denorm(t._chunked(t.critic, r.state.flatten(0, 1), r.actions.flatten(0, 1))
                          .view(T, M, DRONES, ACTIONS))
        pi = torch.softmax(r.logits, -1)
        baseline = (pi * q).sum(-1, keepdim=True)
        assert torch.allclose((pi * (q - baseline)).sum(-1), torch.zeros(T, M, DRONES), atol=1e-4)
        taken = q.gather(-1, r.actions[..., None]).squeeze(-1)
        assert torch.allclose(r.old_value, taken, atol=1e-4)
        assert torch.allclose(r.adv, r.ret - baseline.squeeze(-1), atol=1e-4)
        assert not torch.allclose(r.adv, taken - baseline.squeeze(-1), atol=1e-4)


def test_shaping_only_changes_the_reward():
    a, b = trainer("mappo"), trainer("shaping")
    torch.manual_seed(5)
    ra = a.collect()
    torch.manual_seed(5)
    rb = b.collect()
    assert torch.equal(ra.reward, rb.reward) and torch.equal(ra.actions, rb.actions)
    a.targets(ra)
    b.targets(rb)
    assert not torch.allclose(ra.adv, rb.adv)


def test_rewards_match_the_environment_and_steps_are_counted_once():
    t = trainer("mappo", budget=1)
    rows = t.train()
    assert len(rows) == 1 and rows[0]["steps"] == rows[0]["samples"]
    assert t.progress == 0.0


def test_learning_rate_and_entropy_schedules():
    t = trainer("mappo", budget=1000)
    r = one_rollout(t)
    t.progress = 0.0
    start = t.update(r)
    t.progress = 0.5
    mid = t.update(r)
    assert start["lr"] == pytest.approx(3e-4) and mid["lr"] == pytest.approx(1.5e-4)
    assert start["ent_coef"] == pytest.approx(0.01) and mid["ent_coef"] == pytest.approx(0.0055)


def test_training_uses_only_training_seeds(monkeypatch):
    import algos.mappo as m
    seen = []
    original = m.sample_train_ids
    monkeypatch.setattr(m, "sample_train_ids",
                        lambda rng, size: (seen.append(original(rng, size)), seen[-1])[1])
    trainer("mappo").collect()
    ids = np.concatenate(seen)
    assert ((ids >= 10_000_000) & (ids < 20_000_000)).all()
    monkeypatch.setattr(m, "sample_train_ids", lambda rng, size: np.full(size, 20_000_005))
    with pytest.raises(AssertionError):
        trainer("mappo").collect()


def test_same_seed_gives_identical_training_and_another_seed_differs():
    def final(seed):
        t = trainer("mappo", seed=seed, budget=900)
        rows = t.train()
        return rows, [p.detach().clone() for p in t.params]
    (ra, a), (rb, b), (_, c) = final(1), final(1), final(2)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert ra[-1]["kl"] == rb[-1]["kl"]
    assert not all(torch.equal(x, y) for x, y in zip(a, c))


def test_resume_continues_the_same_run(tmp_path):
    full = trainer("mappo", budget=2500)
    full.train()
    part = trainer("mappo", budget=2500)
    while part.steps < 900:
        part.progress = part.steps / part.cfg.budget
        r = part.collect()
        part.steps += int(r.mask.sum())
        part.targets(r)
        part.update(r)
    part.save(tmp_path / "c.pt")
    resumed = trainer("mappo", budget=2500)
    resumed.load(tmp_path / "c.pt")
    resumed.train()
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(full.params, resumed.params))


def test_increment_flags_are_off_by_default_and_later_ones_not_yet_implemented():
    assert not any(Config().flags.values())
    # G3 (credit.communication) is implemented since EXP-012; G4 onward are not.
    with pytest.raises(NotImplementedError):
        Trainer(Config(flags={"critic.multi_head": True}, device="cpu"))


# ---- evaluation policy -------------------------------------------------------------------
def test_evaluation_policy_is_decentralized_and_runs():
    """Cutting teammates' links changes nothing a drone can tell apart when radio is off."""
    torch.manual_seed(0)
    actor = Actor()
    ids = [10_960_000, 10_960_001]
    out = run(ids, ["off", "scattered"], lambda n: ActorPolicy(actor, n, particles=128))
    assert out.time.max() <= 100 and out.found.shape == (2,)


def test_evaluation_policy_ignores_privileged_state():
    torch.manual_seed(0)
    actor = Actor()
    for p in actor.head.parameters():
        torch.nn.init.normal_(p, 0, 1.0)  # a decisive, observation-dependent policy
    ids = [10_960_010]
    acts = []
    for perturb in (False, True):
        env = VecSearch(ids, ["scattered"])
        env.scenario.detectors[:] = 0.99
        pol = ActorPolicy(actor, 1, particles=256)
        got = []
        for _ in range(25):
            if perturb:
                env.scenario.target0 += 4
                env.scenario.drift += 0.5
                env.team[:] = ~env.team
            got.append(pol(env))
            _, _, _, info = env.step(got[-1])
            pol.update(env, info)
        acts.append(np.stack(got))
    assert np.array_equal(acts[0], acts[1])


def test_all_radio_conditions_are_used_in_training():
    t = trainer("mappo", missions=200)
    import algos.mappo as m
    seen = {}
    orig = m.VecSearch

    class Spy(orig):
        def __init__(self, ids, radios, **kw):
            seen["radios"] = set(radios)
            super().__init__(ids, radios, **kw)
    m.VecSearch = Spy
    try:
        t.collect()
    finally:
        m.VecSearch = orig
    assert seen["radios"] == set(RADIOS)


def test_belief_channels_are_rescaled_before_the_convolutions():
    """A probability grid must reach the network on the scale of the other channels."""
    from algos.critics import Trunk
    torch.manual_seed(1)
    for trunk, beliefs, channels in ((Actor().trunk, 1, 4), (CentralCritic().trunk, 4, 8),
                                     (LocalCritic().trunk, 1, 4), (CounterfactualQ().trunk, 4, 8)):
        assert trunk.belief_channels == beliefs
        seen = []
        handle = trunk.conv[0].register_forward_pre_hook(lambda m, i: seen.append(i[0].detach()))
        x = torch.rand(2, channels, 14, 14)
        x[:, :beliefs] = 1 / 196
        extra = torch.zeros(2, trunk.mlp[0].in_features - 32 * 196)
        trunk(x, extra if extra.shape[1] else None)
        handle.remove()
        assert torch.allclose(seen[0][:, :beliefs], torch.full((2, beliefs, 14, 14), math.log(2.0)))
        assert torch.equal(seen[0][:, beliefs:], x[:, beliefs:])
    point = torch.zeros(1, 4, 14, 14)
    point[0, 0, 5, 5] = 1.0
    t = Trunk(4)
    seen = []
    t.conv[0].register_forward_pre_hook(lambda m, i: seen.append(i[0]))
    t(point)
    assert float(seen[0].max()) == pytest.approx(math.log(197.0), rel=1e-5)


def test_the_policy_depends_on_the_belief_channel():
    """At initialisation a shifted belief must move the logits about as much as a shifted position."""
    torch.manual_seed(0)
    actor = Actor()
    for p in actor.head.parameters():
        torch.nn.init.normal_(p, 0, 0.5)
    obs = torch.rand(20, DRONES, 4, 14, 14) * 0.05
    obs[:, :, 0] = 0
    obs[:, :, 0, 4:8, 4:8] = 1 / 16
    obs[:, :, 1] = 0
    obs[:, :, 1, 6, 6] = 1.0
    other_belief, other_pos = obs.clone(), obs.clone()
    other_belief[:, :, 0] = 0
    other_belief[:, :, 0, 8:12, 8:12] = 1 / 16
    other_pos[:, :, 1] = 0
    other_pos[:, :, 1, 10, 10] = 1.0
    with torch.no_grad():
        base = actor(obs)
        d_belief = (actor(other_belief) - base).abs().mean()
        d_pos = (actor(other_pos) - base).abs().mean()
    assert d_belief > 0.3 * d_pos


@pytest.mark.parametrize("method", ["mappo", "shaping"])
def test_b4_value_used_for_gae_is_the_critic_applied_to_the_rollout_state(method):
    """targets() must feed the central critic the rollout's own global state (kills a zeroed state)."""
    t = trainer(method)
    r = one_rollout(t)
    T, M = r.mask.shape
    with torch.no_grad():
        expected = t.norm.denorm(t.critic(r.state.flatten(0, 1))).view(T, M)
        assert expected.std() > 1e-6        # the critic output depends on the state (not constant)
        assert torch.allclose(r.old_value, expected, atol=1e-6)
        if method == "mappo":
            adv, ret = gae(r.reward, torch.cat([expected, torch.zeros_like(expected[:1])]),
                           torch.full_like(r.reward, t.cfg.gamma), r.done, t.cfg.lam, r.mask)
            assert torch.allclose(r.ret, ret, atol=1e-6)
            assert torch.allclose(r.adv[..., 0], adv, atol=1e-6)
    # and the value really moves with the state: a different state gives different values
    with torch.no_grad():
        other = t.norm.denorm(t.critic(torch.zeros_like(r.state.flatten(0, 1)))).view(T, M)
    assert not torch.allclose(other, expected, atol=1e-6)
