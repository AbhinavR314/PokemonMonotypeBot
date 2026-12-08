"""Step 1 smoke test: two random bots play Gen 9 Monotype on the local server.

Run the local Showdown server first (from showdown/):
    node pokemon-showdown start --no-security 8000

Then:
    .venv/bin/python scripts/random_vs_random.py [n_battles]

Both sides use the Ghost team. This is a plumbing check, not training.
"""

import asyncio
import statistics
import sys
from pathlib import Path

from poke_env import AccountConfiguration
from poke_env.player import RandomPlayer

FORMAT = "gen9monotype"
TEAM_PATH = Path(__file__).resolve().parent.parent / "teams" / "ghost.txt"


async def main(n_battles: int) -> None:
    team = TEAM_PATH.read_text()

    # Local server runs with --no-security, so any username logs in without a password.
    p1 = RandomPlayer(
        account_configuration=AccountConfiguration("RandomGhostA", None),
        battle_format=FORMAT,
        team=team,
    )
    p2 = RandomPlayer(
        account_configuration=AccountConfiguration("RandomGhostB", None),
        battle_format=FORMAT,
        team=team,
    )

    await p1.battle_against(p2, n_battles=n_battles)

    battles = list(p1.battles.values())
    turns = [b.turn for b in battles]
    finished = sum(b.finished for b in battles)

    print(f"Format:           {FORMAT}")
    print(f"Battles finished: {finished}/{n_battles}")
    print(f"P1 wins/losses/ties: {p1.n_won_battles}/{p1.n_lost_battles}/{p1.n_tied_battles}")
    print(f"P2 wins/losses/ties: {p2.n_won_battles}/{p2.n_lost_battles}/{p2.n_tied_battles}")
    print(
        f"Turns per battle: min {min(turns)}, median {statistics.median(turns)}, max {max(turns)}"
    )

    # Success checks agreed for step 1.
    assert finished == n_battles, "not every battle finished"
    assert p1.n_won_battles + p1.n_lost_battles + p1.n_tied_battles == n_battles
    assert p1.n_won_battles == p2.n_lost_battles and p1.n_lost_battles == p2.n_won_battles
    print("All checks passed.")


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 20))
