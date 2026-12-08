"""Step 2 check: watch the priors update during real battles.

A RandomPlayer that, every turn, prints its belief about the opponent's active
Pokemon (top moves, top items, ability) next to what has actually been
revealed. Needs the local server running.

    .venv/bin/python scripts/debug_priors.py [n_battles]
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from poke_env import AccountConfiguration
from poke_env.player import RandomPlayer

from ghostbot.priors import Encoder, Revealed, belief_for, load_default

FORMAT = "gen9monotype"
TEAM = (Path(__file__).resolve().parent.parent / "teams" / "ghost.txt").read_text()


def top(probs, k):
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])[:k]
    return ", ".join(f"{n} {p:.2f}" for n, p in ranked) or "-"


class DebugPriorsPlayer(RandomPlayer):
    def __init__(self, priors, encoder, **kwargs):
        super().__init__(**kwargs)
        self.priors = priors
        self.encoder = encoder

    def choose_move(self, battle):
        opp = battle.opponent_active_pokemon
        if opp is not None:
            seen = Revealed.from_pokemon(opp)
            b = belief_for(seen, self.priors)
            print(f"\nturn {battle.turn:>3}  opp: {opp.species}  (no stats: {b.no_stats})")
            print(f"  revealed moves: {sorted(seen.moves) or '-'}   item: {seen.item}   ability: {seen.ability}")
            print(f"  move belief:    {top(b.moves, 6)}   (sum {sum(b.moves.values()):.2f})")
            print(f"  item belief:    {top(b.items, 3)}")
            print(f"  ability belief: {top(b.abilities, 2)}")
            team_vec = self.encoder.encode_team(battle.opponent_team, self.priors)
            print(f"  encoded team:   shape {team_vec.shape}, nonzeros {int((team_vec > 0).sum())}")
        return super().choose_move(battle)


async def main(n_battles: int) -> None:
    priors, vocab = load_default()
    encoder = Encoder(vocab)
    watcher = DebugPriorsPlayer(
        priors,
        encoder,
        account_configuration=AccountConfiguration("PriorWatcher", None),
        battle_format=FORMAT,
        team=TEAM,
    )
    opponent = RandomPlayer(
        account_configuration=AccountConfiguration("PriorOpponent", None),
        battle_format=FORMAT,
        team=TEAM,
    )
    await watcher.battle_against(opponent, n_battles=n_battles)
    print(f"\nfinished {watcher.n_finished_battles}/{n_battles} battles")


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 1))
