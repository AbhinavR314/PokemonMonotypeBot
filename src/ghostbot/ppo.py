"""Step 5: the PPO math (shaping, GAE, the clipped update).

Follows CleanRL's ppo.py for the update. Differences, from the learner's design:
  - batches are whole battles, so GAE runs per battle and always ends at a
    terminal state (no bootstrap value at the end);
  - illegal actions are masked again when log-probabilities are recomputed;
  - the reward is +-1 at the end plus potential-based shaping.

Nothing here touches poke-env, so all of it is unit-testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from torch import nn

from ghostbot.network import PolicyValueNet


@dataclass
class PPOConfig:
    gamma: float = 0.99          # learner
    gae_lambda: float = 0.95     # learner
    lr: float = 2.5e-4           # the rest: CleanRL defaults (AI-proposed, approved)
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 256
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5


# --------------------------------------------------------------------------- #
# Reward
# --------------------------------------------------------------------------- #

PHI_HP_WEIGHT = 0.25
PHI_STANDING_WEIGHT = 0.25
TEAM_SIZE = 6


def potential(own_hp: float, opp_hp: float, own_standing: int, opp_standing: int) -> float:
    """Phi: the learner's position score (HP remaining + Pokemon standing).

    own_hp / opp_hp are sums of HP fractions (0..6). Range is +-0.5, so the
    biggest possible swing is half the win reward.
    """
    return (
        PHI_HP_WEIGHT * (own_hp - opp_hp) / TEAM_SIZE
        + PHI_STANDING_WEIGHT * (own_standing - opp_standing) / TEAM_SIZE
    )


def shaped_rewards(phis: np.ndarray, final_reward: float, gamma: float) -> np.ndarray:
    """r_t = gamma * Phi(s_{t+1}) - Phi(s_t), with Phi(terminal) = 0, plus the
    win/loss reward on the last step. Because the terms telescope, the
    discounted sum of the shaping part is always -Phi(s_0): shaping cannot
    change which policy is best."""
    next_phis = np.append(phis[1:], 0.0)
    rewards = gamma * next_phis - phis
    rewards[-1] += final_reward
    return rewards.astype(np.float32)


# --------------------------------------------------------------------------- #
# GAE
# --------------------------------------------------------------------------- #


def gae(rewards: np.ndarray, values: np.ndarray, gamma: float, lam: float):
    """Advantages and returns for ONE finished battle.

    delta_t = r_t + gamma * V(s_{t+1}) - V(s_t), with V(terminal) = 0
    adv_t   = delta_t + gamma * lam * adv_{t+1}
    return_t = adv_t + V(s_t)   (the value head's training target)
    """
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    last = 0.0
    for t in reversed(range(n)):
        next_value = values[t + 1] if t + 1 < n else 0.0
        delta = rewards[t] + gamma * next_value - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values.astype(np.float32)


# --------------------------------------------------------------------------- #
# Batch + update
# --------------------------------------------------------------------------- #


def build_batch(trajectories: List[dict], cfg: PPOConfig) -> Dict[str, torch.Tensor]:
    """Turn finished battles into one flat batch. Each trajectory has
    obs, mask, action, logp, value, phi (arrays over its steps) and final_reward."""
    advs, rets = [], []
    for tr in trajectories:
        r = shaped_rewards(tr["phi"], tr["final_reward"], cfg.gamma)
        a, ret = gae(r, tr["value"], cfg.gamma, cfg.gae_lambda)
        advs.append(a)
        rets.append(ret)
    cat = lambda k: np.concatenate([tr[k] for tr in trajectories])
    return {
        "obs": torch.from_numpy(cat("obs")),
        "mask": torch.from_numpy(cat("mask")),
        "action": torch.from_numpy(cat("action")).long(),
        "logp": torch.from_numpy(cat("logp")),
        "value": torch.from_numpy(cat("value")),
        "adv": torch.from_numpy(np.concatenate(advs)),
        "ret": torch.from_numpy(np.concatenate(rets)),
    }


def explained_variance(values: torch.Tensor, returns: torch.Tensor) -> float:
    """1 = the value head predicts returns perfectly, 0 = no better than a
    constant, negative = worse than a constant."""
    var = returns.var()
    return float("nan") if var == 0 else float(1 - (returns - values).var() / var)


def ppo_update(
    net: PolicyValueNet, optimizer: torch.optim.Optimizer, batch: Dict[str, torch.Tensor], cfg: PPOConfig
) -> Dict[str, float]:
    n = batch["obs"].shape[0]
    stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}
    net.train()
    for _ in range(cfg.epochs):
        order = torch.randperm(n)
        for start in range(0, n, cfg.minibatch):
            idx = order[start : start + cfg.minibatch]
            if len(idx) < 2:
                continue
            logits, value = net(batch["obs"][idx])
            dist = net.masked_distribution(logits, batch["mask"][idx])  # same mask as when acting
            new_logp = dist.log_prob(batch["action"][idx])
            log_ratio = new_logp - batch["logp"][idx]
            ratio = log_ratio.exp()

            adv = batch["adv"][idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            # Clipped objective: take the more pessimistic of the two estimates.
            policy_loss = -torch.min(
                ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv
            ).mean()
            value_loss = 0.5 * (value - batch["ret"][idx]).pow(2).mean()
            entropy = dist.entropy().mean()
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                stats["approx_kl"].append(float(((ratio - 1) - log_ratio).mean()))
                stats["clip_frac"].append(float(((ratio - 1).abs() > cfg.clip).float().mean()))
            stats["policy_loss"].append(policy_loss.item())
            stats["value_loss"].append(value_loss.item())
            stats["entropy"].append(entropy.item())
    net.eval()
    out = {k: float(np.mean(v)) for k, v in stats.items()}
    out["explained_variance"] = explained_variance(batch["value"], batch["ret"])
    out["steps"] = n
    return out
