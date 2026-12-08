"""Step 5: collecting experience from live battles (player callbacks).

GhostPlayer plays with the network. With record=True it stores one step per
decision, keyed by battle, and closes the battle's list when poke-env reports
the battle finished. `take_finished()` hands the closed battles to the trainer.

SampleTeams gives an opponent a different Smogon sample team each battle.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from poke_env.player import Player
from poke_env.teambuilder import Teambuilder

from ghostbot.actions import ActionMapper
from ghostbot.features import ObservationEncoder
from ghostbot.network import PolicyValueNet
from ghostbot.ppo import TEAM_SIZE, potential
from ghostbot.priors import ROOT

TEAMS_DIR = ROOT / "teams"


class SampleTeams(Teambuilder):
    """Gives a different opponent team each battle. Picks a type uniformly,
    then a team of that type (AI-proposed, approved), so types with more teams
    are not seen more often.

    `pool` is "train" or "heldout", as listed in teams/split.json (made by
    scripts/make_split.py). Held-out teams are never used in training.
    """

    def __init__(self, pool: str = "train", teams_dir: Path = TEAMS_DIR, rng: random.Random | None = None):
        split = json.loads((teams_dir / "split.json").read_text())
        self.pool = pool
        self.by_type: Dict[str, List[str]] = defaultdict(list)
        self.files: Dict[str, str] = {}
        for entry in split[pool]:
            text = "\n".join(l.rstrip() for l in (teams_dir / entry["file"]).read_text().splitlines())
            packed = self.join_team(self.parse_showdown_team(text.strip()))
            self.by_type[entry["type"]].append(packed)
            self.files[packed] = entry["file"]
        self.types = sorted(self.by_type)
        self.rng = rng or random.Random()

    def yield_team(self) -> str:
        return self.rng.choice(self.by_type[self.rng.choice(self.types)])


def battle_potential(battle) -> float:
    """Phi for a live battle. Opponents not yet seen count as full HP."""
    own = list(battle.team.values())
    own_hp = sum(m.current_hp_fraction for m in own)
    own_standing = sum(not m.fainted for m in own)
    seen = list(battle.opponent_team.values())
    n_opp = max(len(battle.teampreview_opponent_team), len(seen)) or TEAM_SIZE
    opp_hp = (n_opp - len(seen)) + sum(m.current_hp_fraction for m in seen)
    opp_standing = n_opp - sum(m.fainted for m in seen)
    return potential(own_hp, opp_hp, own_standing, opp_standing)


class GhostPlayer(Player):
    def __init__(
        self,
        net: PolicyValueNet,
        encoder: ObservationEncoder,
        record: bool = True,
        greedy: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.net = net
        self.encoder = encoder
        self.mapper = ActionMapper(encoder.own_order)
        self.record = record
        self.greedy = greedy
        self._open: Dict[str, List[tuple]] = defaultdict(list)
        self._finished: List[dict] = []
        self.empty_masks = 0

    def choose_move(self, battle):
        mask = self.mapper.legal_mask(battle)
        if not mask.any():  # nothing we can map: let poke-env pick, don't record
            self.empty_masks += 1
            return self.choose_random_move(battle)
        obs = self.encoder.encode(battle)
        action, logp, value = self.net.act(
            torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0), greedy=self.greedy
        )
        action = int(action)
        if self.record:
            self._open[battle.battle_tag].append(
                (obs, mask, action, float(logp), float(value), battle_potential(battle))
            )
        return self.mapper.to_order(self, battle, action)

    def _battle_finished_callback(self, battle):
        steps = self._open.pop(battle.battle_tag, None)
        if not steps:
            return
        final = 1.0 if battle.won else (-1.0 if battle.lost else 0.0)  # tie = 0
        obs, mask, action, logp, value, phi = zip(*steps)
        self._finished.append(
            {
                "obs": np.stack(obs),
                "mask": np.stack(mask),
                "action": np.asarray(action, dtype=np.int64),
                "logp": np.asarray(logp, dtype=np.float32),
                "value": np.asarray(value, dtype=np.float32),
                "phi": np.asarray(phi, dtype=np.float32),
                "final_reward": final,
            }
        )

    def take_finished(self) -> List[dict]:
        out, self._finished = self._finished, []
        return out
