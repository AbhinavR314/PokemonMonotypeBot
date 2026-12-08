"""Step 4: the 10-action layout, legal mask, and conversion to Showdown orders.

Layout (learner's decision):
  0-3  active Pokemon's moves, in its moveset order (same order the features use)
  4-9  switch to a fixed teammate, in team-file order:
       Flutter Mane, Gholdengo, Sinistcha, Dragapult, Spectrier, Zoroark-Hisui

The active Pokemon's own switch, fainted teammates, and anything poke-env does
not list as available are masked. AI addition (approved): if poke-env offers a
move that is not one of the four (Struggle, a recharge turn), it takes action 0
on its own.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

import numpy as np
from poke_env.battle import Move, Pokemon

from ghostbot.priors import to_id

N_MOVES = 4
N_SWITCHES = 6
N_ACTIONS = N_MOVES + N_SWITCHES


class ActionMapper:
    def __init__(self, own_order: Sequence[str]):
        assert len(own_order) == N_SWITCHES
        self.own_order = list(own_order)  # species ids in team-file order

    # ---- move slots --------------------------------------------------------- #

    @staticmethod
    def move_slots(battle) -> List[Optional[Move]]:
        """What actions 0-3 mean this turn. Matches features._own_moves:
        the active Pokemon's moves in moveset order. An available move that is
        not among them (Struggle, recharge) replaces slot 0 and is the only
        legal move."""
        user = battle.active_pokemon
        slots: List[Optional[Move]] = list(user.moves.values())[:N_MOVES] if user else []
        slots += [None] * (N_MOVES - len(slots))
        slot_ids = {m.id for m in slots if m is not None}
        extra = [m for m in battle.available_moves if m.id not in slot_ids]
        if extra:
            slots = [extra[0], None, None, None]
        return slots

    def switch_targets(self, battle) -> List[Optional[Pokemon]]:
        """What actions 4-9 mean: always the same teammate per index."""
        available = {to_id(p.species): p for p in battle.available_switches}
        return [available.get(sp) for sp in self.own_order]

    # ---- public ------------------------------------------------------------- #

    def legal_mask(self, battle) -> np.ndarray:
        mask = np.zeros(N_ACTIONS, dtype=bool)
        available_ids = {m.id for m in battle.available_moves}
        for i, mv in enumerate(self.move_slots(battle)):
            mask[i] = mv is not None and mv.id in available_ids
        for j, target in enumerate(self.switch_targets(battle)):
            mask[N_MOVES + j] = target is not None
        return mask

    def to_action(self, battle, index: int) -> Union[Move, Pokemon]:
        """The poke-env Move or Pokemon for an action index. Raises if illegal."""
        if not self.legal_mask(battle)[index]:
            raise ValueError(f"action {index} is not legal this turn")
        if index < N_MOVES:
            return self.move_slots(battle)[index]
        return self.switch_targets(battle)[index - N_MOVES]

    def to_order(self, player, battle, index: int):
        return player.create_order(self.to_action(battle, index))
