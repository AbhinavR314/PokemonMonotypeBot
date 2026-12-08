"""Step 4: the policy/value network.

Structured body (learner's decision): one small encoder is shared by all six
opponent slots, so whatever it learns about a species applies in every slot.

  obs (9262) ──split──┬─ own_team, own_active, own_moves, opp_active, field ──────┐
                      └─ opp_team → 6 × [1400] → shared encoder → 6 × [64] ───────┤
                                                                     concat (1246)┘
                                                     trunk 256 → 256 (ReLU)
                                                     ├─ policy head → 10 logits (masked)
                                                     └─ value head  → 1

Sizes are AI-proposed starting points (approved), easy to change.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.distributions import Categorical

from ghostbot.actions import N_ACTIONS

BLOCK_ORDER = ["own_team", "own_active", "own_moves", "opp_team", "opp_active", "field"]


class PolicyValueNet(nn.Module):
    def __init__(
        self,
        block_sizes: Dict[str, int],
        opp_hidden: int = 128,
        opp_out: int = 64,
        trunk: int = 256,
        n_actions: int = N_ACTIONS,
    ):
        super().__init__()
        assert list(block_sizes) == BLOCK_ORDER, "block order must match the features"
        self.block_sizes = dict(block_sizes)
        assert self.block_sizes["opp_team"] % 6 == 0
        self.per_opp = self.block_sizes["opp_team"] // 6

        self.opp_encoder = nn.Sequential(
            nn.Linear(self.per_opp, opp_hidden),
            nn.ReLU(),
            nn.Linear(opp_hidden, opp_out),
            nn.ReLU(),
        )
        other = sum(v for k, v in self.block_sizes.items() if k != "opp_team")
        self.trunk = nn.Sequential(
            nn.Linear(other + 6 * opp_out, trunk),
            nn.ReLU(),
            nn.Linear(trunk, trunk),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(trunk, n_actions)
        self.value_head = nn.Linear(trunk, 1)

    @property
    def obs_size(self) -> int:
        return sum(self.block_sizes.values())

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """obs: (batch, obs_size) -> (logits (batch, n_actions), value (batch,))."""
        blocks = dict(zip(BLOCK_ORDER, torch.split(obs, list(self.block_sizes.values()), dim=-1)))
        opp = blocks.pop("opp_team").reshape(obs.shape[0], 6, self.per_opp)
        opp = self.opp_encoder(opp).flatten(start_dim=1)  # same weights for all 6 slots
        x = torch.cat([blocks[k] for k in BLOCK_ORDER if k != "opp_team"] + [opp], dim=-1)
        h = self.trunk(x)
        return self.policy_head(h), self.value_head(h).squeeze(-1)

    @staticmethod
    def masked_distribution(logits: torch.Tensor, mask: torch.Tensor) -> Categorical:
        """Illegal actions get -inf logits, so probability exactly 0."""
        return Categorical(logits=logits.masked_fill(~mask, float("-inf")))

    @torch.no_grad()
    def act(
        self, obs: torch.Tensor, mask: torch.Tensor, greedy: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or argmax) an action. Returns action, log-prob, value."""
        logits, value = self(obs)
        dist = self.masked_distribution(logits, mask)
        action = dist.probs.argmax(-1) if greedy else dist.sample()
        return action, dist.log_prob(action), value


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
