"""Step 5: evaluation against fixed bots, and checkpoint loading."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Dict, Type

import torch
from poke_env import AccountConfiguration
from poke_env.player import MaxBasePowerPlayer, Player, RandomPlayer, SimpleHeuristicsPlayer

from ghostbot.features import DEFAULT_TEAM, ObservationEncoder
from ghostbot.network import PolicyValueNet
from ghostbot.rollout import GhostPlayer, SampleTeams

FORMAT = "gen9monotype"
BOTS: Dict[str, Type[Player]] = {
    "random": RandomPlayer,
    "maxpower": MaxBasePowerPlayer,
    "heuristics": SimpleHeuristicsPlayer,
}


def account(prefix: str) -> AccountConfiguration:
    # Unique per player object; Showdown names are at most 18 characters.
    return AccountConfiguration(f"{prefix[:9]}{uuid.uuid4().hex[:8]}", None)


def save_checkpoint(path: Path, net: PolicyValueNet, update: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "sizes": net.block_sizes, "update": update}, path)


def load_checkpoint(path: Path) -> PolicyValueNet:
    ckpt = torch.load(path, map_location="cpu")
    net = PolicyValueNet(ckpt["sizes"])
    net.load_state_dict(ckpt["model"])
    return net.eval()


async def evaluate(
    net: PolicyValueNet,
    encoder: ObservationEncoder,
    bot: str,
    n_games: int,
    greedy: bool = True,
    concurrent: int = 10,
    pool: str = "train",
) -> float:
    """Win rate of the network (no recording) against a fixed bot that uses a
    random team each game, drawn from the training pool
    or the held-out set."""
    me = GhostPlayer(
        net, encoder, record=False, greedy=greedy,
        account_configuration=account("Eval"), battle_format=FORMAT,
        team=DEFAULT_TEAM.read_text(), max_concurrent_battles=concurrent,
    )
    opp = BOTS[bot](
        account_configuration=account(bot), battle_format=FORMAT,
        team=SampleTeams(pool), max_concurrent_battles=concurrent,
    )
    await me.battle_against(opp, n_battles=n_games)
    assert me.n_finished_battles == n_games, f"{me.n_finished_battles}/{n_games} finished"
    return me.n_won_battles / n_games
