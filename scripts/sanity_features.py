"""Step 3 check: encode every turn of real battles and check the vectors.

Checks on every turn: constant size, no NaN/inf, each block within its
expected range, all six opponent slots filled from team preview.
Needs the local server running.

    .venv/bin/python scripts/sanity_features.py [n_battles]
"""

import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from poke_env import AccountConfiguration
from poke_env.player import RandomPlayer

from ghostbot.features import load_default_encoder

FORMAT = "gen9monotype"
TEAM = (Path(__file__).resolve().parent.parent / "teams" / "ghost.txt").read_text()

# Generous bounds per block; anything outside means an encoding bug.
BOUNDS = {
    "own_team": (0.0, 1.0),
    "own_active": (-1.0, 1.0),
    "own_moves": (-1.0, 2.0),  # base power / 150 can exceed 1
    "opp_team": (0.0, 4.0),  # priors' move "other" slot is an expected count
    "opp_active": (-1.0, 1.0),
    "field": (0.0, 1.0),
}


class SanityPlayer(RandomPlayer):
    def __init__(self, encoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.turns_checked = 0
        self.mins = {k: np.inf for k in BOUNDS}
        self.maxs = {k: -np.inf for k in BOUNDS}
        self.problems = []

    def choose_move(self, battle):
        vec = self.encoder.encode(battle)
        tag = f"{battle.battle_tag} turn {battle.turn}"
        if vec.shape != (self.encoder.size,):
            self.problems.append(f"{tag}: shape {vec.shape}")
        if not np.isfinite(vec).all():
            self.problems.append(f"{tag}: NaN/inf")
        start = 0
        for name, size in self.encoder.sizes.items():
            block = vec[start : start + size]
            start += size
            lo, hi = BOUNDS[name]
            self.mins[name] = min(self.mins[name], float(block.min()))
            self.maxs[name] = max(self.maxs[name], float(block.max()))
            if block.min() < lo - 1e-6 or block.max() > hi + 1e-6:
                self.problems.append(f"{tag}: {name} out of range [{block.min():.2f}, {block.max():.2f}]")
        filled = sum(m is not None for m in self.encoder.opponent_slots(battle))
        if filled != 6:
            self.problems.append(f"{tag}: only {filled} opponent slots filled")
        self.turns_checked += 1
        return super().choose_move(battle)


async def main(n_battles: int) -> None:
    encoder = load_default_encoder()
    print(f"vector size: {encoder.size}  blocks: {encoder.sizes}")
    p1 = SanityPlayer(
        encoder,
        account_configuration=AccountConfiguration("FeatureCheck", None),
        battle_format=FORMAT,
        team=TEAM,
    )
    p2 = RandomPlayer(
        account_configuration=AccountConfiguration("FeatureOpp", None),
        battle_format=FORMAT,
        team=TEAM,
    )
    await p1.battle_against(p2, n_battles=n_battles)
    print(f"battles: {p1.n_finished_battles}/{n_battles}, turns encoded: {p1.turns_checked}")
    for name in BOUNDS:
        print(f"  {name:<10} observed range [{p1.mins[name]:.2f}, {p1.maxs[name]:.2f}]")
    if p1.problems:
        print(f"{len(p1.problems)} problems, first 10:")
        for p in p1.problems[:10]:
            print("  ", p)
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 5))
