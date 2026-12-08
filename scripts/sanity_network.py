"""Step 4 check: the action mapping and network in live battles.

1. MaskedRandomPlayer picks uniformly among *our* legal mask and sends the
   order through *our* mapping. Any mistake shows up as a Showdown rejection.
2. NetworkPlayer runs the full pipeline (features -> untrained network ->
   mask -> order). It should play like a random bot and never be rejected.

Both play against poke-env's RandomPlayer. Needs the local server running.

    .venv/bin/python scripts/sanity_network.py [n_battles_each]
"""

import asyncio
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from poke_env import AccountConfiguration
from poke_env.player import Player, RandomPlayer

from ghostbot.actions import ActionMapper
from ghostbot.features import load_default_encoder
from ghostbot.network import PolicyValueNet, count_parameters

FORMAT = "gen9monotype"
TEAM = (Path(__file__).resolve().parent.parent / "teams" / "ghost.txt").read_text()


class ErrorCounter(logging.Handler):
    """Counts Showdown 'error' messages that poke-env logs for a player."""

    def __init__(self):
        super().__init__()
        self.errors = []

    def emit(self, record):
        msg = record.getMessage()
        if "Error message received" in msg or "bigerror" in msg:
            self.errors.append(msg)


class CheckedPlayer(Player):
    def __init__(self, mapper, **kwargs):
        # poke-env logs Showdown errors at level 25; the default (30) drops them
        # before our counter sees them.
        kwargs.setdefault("log_level", 25)
        super().__init__(**kwargs)
        self.mapper = mapper
        self.counter = ErrorCounter()
        self.logger.addHandler(self.counter)
        self.decisions = 0
        self.empty_masks = 0
        self.action_counts = np.zeros(10, dtype=int)

    def pick(self, battle, mask) -> int:
        raise NotImplementedError

    def choose_move(self, battle):
        mask = self.mapper.legal_mask(battle)
        if not mask.any():
            self.empty_masks += 1
            return self.choose_random_move(battle)
        index = self.pick(battle, mask)
        self.decisions += 1
        self.action_counts[index] += 1
        return self.mapper.to_order(self, battle, index)


class MaskedRandomPlayer(CheckedPlayer):
    def pick(self, battle, mask):
        return int(np.random.choice(np.flatnonzero(mask)))


class NetworkPlayer(CheckedPlayer):
    def __init__(self, mapper, encoder, net, **kwargs):
        super().__init__(mapper, **kwargs)
        self.encoder = encoder
        self.net = net

    def pick(self, battle, mask):
        obs = torch.from_numpy(self.encoder.encode(battle)).unsqueeze(0)
        action, _, _ = self.net.act(obs, torch.from_numpy(mask).unsqueeze(0))
        return int(action)


async def run(player, name, n):
    opp = RandomPlayer(
        account_configuration=AccountConfiguration(f"{name}Opp", None),
        battle_format=FORMAT,
        team=TEAM,
    )
    await player.battle_against(opp, n_battles=n)
    print(f"\n{name}")
    print(f"  battles finished: {player.n_finished_battles}/{n}  (won {player.n_won_battles})")
    print(f"  decisions: {player.decisions}  empty masks: {player.empty_masks}")
    print(f"  Showdown rejections: {len(player.counter.errors)}")
    print(f"  actions used (0-3 moves, 4-9 Flutter..Zoroark): {player.action_counts.tolist()}")
    for e in player.counter.errors[:5]:
        print("   ", e)
    return player.n_finished_battles == n and not player.counter.errors and not player.empty_masks


async def main(n: int):
    encoder = load_default_encoder()
    mapper = ActionMapper(encoder.own_order)
    torch.manual_seed(0)
    net = PolicyValueNet(encoder.sizes).eval()
    print(f"network parameters: {count_parameters(net):,}")

    ok1 = await run(
        MaskedRandomPlayer(
            mapper,
            account_configuration=AccountConfiguration("MaskedRandom", None),
            battle_format=FORMAT,
            team=TEAM,
        ),
        "MaskedRandom",
        n,
    )
    ok2 = await run(
        NetworkPlayer(
            mapper,
            encoder,
            net,
            account_configuration=AccountConfiguration("UntrainedNet", None),
            battle_format=FORMAT,
            team=TEAM,
        ),
        "UntrainedNet",
        n,
    )
    if ok1 and ok2:
        print("\nAll checks passed.")
    else:
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 20))
