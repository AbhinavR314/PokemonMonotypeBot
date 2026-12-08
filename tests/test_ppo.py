"""Unit tests for the PPO math (step 5). No battles needed."""

import numpy as np
import pytest
import torch

from ghostbot.network import PolicyValueNet
from ghostbot.ppo import PPOConfig, build_batch, gae, potential, ppo_update, shaped_rewards
from ghostbot.rollout import SampleTeams

SIZES = {"own_team": 60, "own_active": 233, "own_moves": 200,
         "opp_team": 8400, "opp_active": 233, "field": 136}


# ---- potential and shaping -------------------------------------------------- #


def test_potential_is_zero_when_even_and_bounded():
    assert potential(6, 6, 6, 6) == 0
    assert potential(6, 0, 6, 0) == pytest.approx(0.5)
    assert potential(0, 6, 0, 6) == pytest.approx(-0.5)


def test_potential_rewards_hp_and_standing_separately():
    assert potential(6, 5.5, 6, 6) > 0          # chip damage
    assert potential(5, 5, 5, 6) < 0            # same HP, but we lost one more


@pytest.mark.parametrize("final", [1.0, -1.0, 0.0])
def test_shaping_telescopes(final):
    # Discounted sum of shaped rewards = gamma^(T-1) * final - Phi(s_0),
    # whatever happened in between. This is what "cannot change the best
    # policy" means in practice.
    rng = np.random.default_rng(0)
    phis = rng.uniform(-0.5, 0.5, size=12).astype(np.float32)
    gamma = 0.99
    r = shaped_rewards(phis, final, gamma)
    total = sum(gamma**t * r[t] for t in range(len(r)))
    assert total == pytest.approx(gamma ** (len(r) - 1) * final - phis[0], abs=1e-5)


def test_no_shaping_when_phi_is_zero():
    r = shaped_rewards(np.zeros(5, dtype=np.float32), 1.0, 0.99)
    assert r.tolist() == [0, 0, 0, 0, 1]


# ---- GAE ------------------------------------------------------------------- #


def test_gae_hand_worked():
    # 3 steps, reward only at the end, gamma = lam = 0.5 so the sums are easy.
    r = np.array([0, 0, 1], dtype=np.float32)
    v = np.array([0.2, 0.4, 0.6], dtype=np.float32)
    # deltas: 0+0.5*0.4-0.2 = 0.0 ; 0+0.5*0.6-0.4 = -0.1 ; 1+0-0.6 = 0.4
    # adv2 = 0.4 ; adv1 = -0.1+0.25*0.4 = 0.0 ; adv0 = 0.0+0.25*0.0 = 0.0
    adv, ret = gae(r, v, 0.5, 0.5)
    assert adv == pytest.approx([0.0, 0.0, 0.4], abs=1e-6)
    assert ret == pytest.approx([0.2, 0.4, 1.0], abs=1e-6)


def test_gae_lambda_one_is_monte_carlo():
    r = np.array([0.1, -0.2, 1.0], dtype=np.float32)
    v = np.array([0.3, -0.1, 0.5], dtype=np.float32)
    g = 0.9
    _, ret = gae(r, v, g, 1.0)
    mc = [r[0] + g * r[1] + g * g * r[2], r[1] + g * r[2], r[2]]
    assert ret == pytest.approx(mc, abs=1e-6)


def test_gae_lambda_zero_is_one_step_td():
    r = np.array([0.1, -0.2, 1.0], dtype=np.float32)
    v = np.array([0.3, -0.1, 0.5], dtype=np.float32)
    adv, _ = gae(r, v, 0.9, 0.0)
    assert adv == pytest.approx([0.1 + 0.9 * -0.1 - 0.3, -0.2 + 0.9 * 0.5 + 0.1, 0.5], abs=1e-6)


# ---- update ---------------------------------------------------------------- #


def fake_trajectory(net, n, final, good_action, rng):
    obs = rng.normal(size=(n, net.obs_size)).astype(np.float32)
    mask = np.zeros((n, 10), dtype=bool)
    mask[:, [0, 1, 5]] = True
    with torch.no_grad():
        a, lp, v = net.act(torch.from_numpy(obs), torch.from_numpy(mask))
    if good_action is not None:
        a = torch.full_like(a, good_action)
        logits, _ = net(torch.from_numpy(obs))
        lp = net.masked_distribution(logits, torch.from_numpy(mask)).log_prob(a).detach()
    return {"obs": obs, "mask": mask, "action": a.numpy(), "logp": lp.numpy(),
            "value": v.numpy(), "phi": np.zeros(n, dtype=np.float32), "final_reward": final}


def test_update_raises_probability_of_rewarded_action():
    # Battles where action 5 was always taken win; action 0 battles lose.
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = PolicyValueNet(SIZES)
    cfg = PPOConfig(minibatch=64)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    trajs = [fake_trajectory(net, 20, 1.0, 5, rng) for _ in range(4)] + [
        fake_trajectory(net, 20, -1.0, 0, rng) for _ in range(4)
    ]
    batch = build_batch(trajs, cfg)

    def prob(action):
        with torch.no_grad():
            logits, _ = net(batch["obs"])
            return float(net.masked_distribution(logits, batch["mask"]).probs[:, action].mean())

    before5, before0 = prob(5), prob(0)
    stats = ppo_update(net, opt, batch, cfg)
    assert prob(5) > before5 and prob(0) < before0
    assert stats["steps"] == 160
    for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac"):
        assert np.isfinite(stats[k]), k


def test_update_never_gives_probability_to_masked_actions():
    torch.manual_seed(0)
    rng = np.random.default_rng(1)
    net = PolicyValueNet(SIZES)
    cfg = PPOConfig(minibatch=32)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    batch = build_batch([fake_trajectory(net, 30, 1.0, None, rng) for _ in range(3)], cfg)
    ppo_update(net, opt, batch, cfg)
    logits, _ = net(batch["obs"])
    probs = net.masked_distribution(logits, batch["mask"]).probs
    assert torch.all(probs[~batch["mask"]] == 0)


# ---- sample teams ---------------------------------------------------------- #


def test_team_pools_cover_all_types_and_do_not_overlap():
    train, held = SampleTeams("train"), SampleTeams("heldout")
    assert len(train.types) == 18 and len(held.types) == 18
    assert not set(train.files.values()) & set(held.files.values())
    assert not set(train.files) & set(held.files)  # no identical packed team in both


def test_types_are_drawn_evenly():
    import random
    teams = SampleTeams("train", rng=random.Random(0))
    owner = {t: ty for ty, ts in teams.by_type.items() for t in ts}
    counts = {ty: 0 for ty in teams.types}
    for _ in range(3600):
        counts[owner[teams.yield_team()]] += 1
    # uniform over types: 200 expected each, however many teams a type has
    assert min(counts.values()) > 140 and max(counts.values()) < 260
