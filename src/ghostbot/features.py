"""Step 3: the full observation vector.

`ObservationEncoder.encode(battle)` returns one flat float32 vector built from:

  own team (6 fixed slots) | own active (boosts, effects) | own active's 4 moves
  | opponent team (6 slots: species one-hot, types, base stats, visible state,
    usage-stat priors) | opponent active (boosts, effects) | field

Design decisions are the learner's (step 3 checkpoint); approved AI additions
are noted inline.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
from poke_env.battle import (
    Effect,
    Field,
    MoveCategory,
    Pokemon,
    PokemonType,
    SideCondition,
    Status,
    Weather,
)
from poke_env.battle.side_condition import STACKABLE_CONDITIONS

from ghostbot.priors import (
    ROOT,
    Encoder as PriorEncoder,
    Revealed,
    SpeciesPrior,
    Vocab,
    belief_for,
    to_id,
)

DEFAULT_SPECIES_VOCAB = ROOT / "data" / "species_vocab.json"
DEFAULT_TEAM = ROOT / "teams" / "ghost.txt"

TYPES = [t for t in PokemonType if t.name not in ("THREE_QUESTION_MARKS", "STELLAR")]
STATUSES = [s for s in Status if s is not Status.FNT]  # fainted is its own flag
BOOSTS = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
BASE_STATS = ["hp", "atk", "def", "spa", "spd", "spe"]
EFFECTS = list(Effect)
FIELDS = list(Field)
WEATHERS = list(Weather)
SIDE_CONDITIONS = list(SideCondition)
CATEGORIES = [MoveCategory.PHYSICAL, MoveCategory.SPECIAL, MoveCategory.STATUS]
OTHER_SPECIES = "<other>"

TURN_SCALE = 8.0  # turns elapsed / 8, capped at 1 (AI addition: elapsed, not remaining)


# --------------------------------------------------------------------------- #
# Team file helpers
# --------------------------------------------------------------------------- #


def parse_team(text: str) -> List[dict]:
    """Minimal Showdown export parser: species and moves, in file order."""
    mons = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [l.strip() for l in block.strip().splitlines() if l.strip()]
        species = lines[0].split("@")[0].strip()
        species = re.sub(r"\s*\((M|F)\)$", "", species)
        if "(" in species:  # "Nickname (Species)"
            species = species[species.rindex("(") + 1 : species.rindex(")")]
        moves = [to_id(l[1:]) for l in lines if l.startswith("-")]
        mons.append({"species": to_id(species), "moves": moves})
    return mons


# --------------------------------------------------------------------------- #
# Encoder
# --------------------------------------------------------------------------- #


def _one_hot(value, options: Sequence) -> List[float]:
    return [1.0 if value == o else 0.0 for o in options]


def _elapsed(battle_turn: int, start_turn: int) -> float:
    return min(max(battle_turn - start_turn, 0) / TURN_SCALE, 1.0)


class ObservationEncoder:
    def __init__(
        self,
        priors: Mapping[str, SpeciesPrior],
        vocab: Vocab,
        species: Sequence[str],
        team_text: str,
    ):
        self.priors = priors
        self.prior_encoder = PriorEncoder(vocab)
        self.species = list(species)
        if self.species[-1] != OTHER_SPECIES:
            self.species.append(OTHER_SPECIES)
        self._species_idx = {s: i for i, s in enumerate(self.species)}

        team = parse_team(team_text)
        # AI addition: fixed own slots in team-file order.
        self.own_order = [m["species"] for m in team]
        # Move identity vocabulary: every move on the team, in file order.
        self.team_moves = list(dict.fromkeys(m for mon in team for m in mon["moves"]))
        self._move_idx = {m: i for i, m in enumerate(self.team_moves)}

        self.sizes = {
            "own_team": 6 * self._own_mon_size(),
            "own_active": len(BOOSTS) + len(EFFECTS),
            "own_moves": 4 * self._move_size(),
            "opp_team": 6 * (self._opp_mon_size() + self.prior_encoder.size),
            "opp_active": len(BOOSTS) + len(EFFECTS),
            "field": self._field_size(),
        }
        self.size = sum(self.sizes.values())

    # ---- sizes -------------------------------------------------------------- #

    @staticmethod
    def _own_mon_size() -> int:
        return 1 + len(STATUSES) + 1 + 1 + 1  # hp, status, fainted, active, item held

    def _move_size(self) -> int:
        # identity, type, category, bp, acc, priority, pp, mult, immune, n/a, stab
        return len(self.team_moves) + len(TYPES) + len(CATEGORIES) + 8

    def _opp_mon_size(self) -> int:
        # species, types, base stats, hp, status, fainted, active
        return len(self.species) + len(TYPES) + len(BASE_STATS) + 1 + len(STATUSES) + 2

    @staticmethod
    def _field_size() -> int:
        return (len(WEATHERS) + 1) + 2 * len(FIELDS) + 2 * 2 * len(SIDE_CONDITIONS)

    # ---- blocks ------------------------------------------------------------- #

    @staticmethod
    def _visible_state(mon: Optional[Pokemon]) -> List[float]:
        """hp fraction, status one-hot, fainted, active."""
        if mon is None:
            return [0.0] * (1 + len(STATUSES) + 2)
        return (
            [float(mon.current_hp_fraction)]
            + _one_hot(mon.status, STATUSES)
            + [float(mon.fainted), float(mon.active)]
        )

    def _own_team(self, battle) -> List[float]:
        by_species = {to_id(m.species): m for m in battle.team.values()}
        out: List[float] = []
        for sp in self.own_order:
            mon = by_species.get(sp)
            held = mon is not None and bool(mon.item) and mon.item != "unknown_item"
            out += self._visible_state(mon) + [float(held)]
        return out

    @staticmethod
    def _active_block(mon: Optional[Pokemon]) -> List[float]:
        if mon is None:
            return [0.0] * (len(BOOSTS) + len(EFFECTS))
        boosts = [mon.boosts.get(b, 0) / 6.0 for b in BOOSTS]
        effects = [1.0 if e in mon.effects else 0.0 for e in EFFECTS]
        return boosts + effects

    def _move_features(self, move, user: Pokemon, target: Optional[Pokemon]) -> List[float]:
        if move is None:
            return [0.0] * self._move_size()
        identity = [0.0] * len(self.team_moves)
        if move.id in self._move_idx:
            identity[self._move_idx[move.id]] = 1.0

        is_status = move.category == MoveCategory.STATUS
        mult_value, immune, not_applicable = 0.0, 0.0, 0.0
        if is_status:
            not_applicable = 1.0  # learner: "other" for status moves
        elif target is not None:
            mult = target.damage_multiplier(move)
            if mult == 0:
                immune = 1.0
            else:
                mult_value = math.log2(mult) / 2.0  # AI addition: 1/4..4 -> -1..1

        accuracy = move.accuracy if isinstance(move.accuracy, (int, float)) else 1.0
        pp = move.current_pp / move.max_pp if move.max_pp else 0.0
        stab = float(move.type in user.types) if not is_status else 0.0
        return (
            identity
            + _one_hot(move.type, TYPES)
            + _one_hot(move.category, CATEGORIES)
            + [
                move.base_power / 150.0,
                float(accuracy),
                move.priority / 5.0,
                float(pp),
                mult_value,
                immune,
                not_applicable,
                stab,
            ]
        )

    def _own_moves(self, battle) -> List[float]:
        # Same slots the action mapper uses, so feature slot i describes action i.
        from ghostbot.actions import ActionMapper

        user = battle.active_pokemon
        moves = ActionMapper.move_slots(battle)
        target = battle.opponent_active_pokemon
        out: List[float] = []
        for mv in moves:
            out += self._move_features(mv, user, target)
        return out

    def opponent_slots(self, battle) -> List[Optional[Pokemon]]:
        """Six opponent Pokemon in team-preview order. A Pokemon that has
        appeared is replaced by poke-env's live object for it (revealed moves,
        HP, status). Illusion is out of scope: matching is by species."""
        live = {to_id(m.species): m for m in battle.opponent_team.values()}
        preview = [to_id(m.species) for m in battle.teampreview_opponent_team]
        slots: List[Optional[Pokemon]] = []
        for sp in preview:
            if sp in live:
                slots.append(live.pop(sp))
            else:
                slots.append(next(m for m in battle.teampreview_opponent_team if to_id(m.species) == sp))
        slots += list(live.values())  # seen but not in preview (should not happen)
        slots = slots[:6]
        return slots + [None] * (6 - len(slots))

    def _opp_team(self, battle) -> List[float]:
        out: List[float] = []
        for mon in self.opponent_slots(battle):
            if mon is None:
                out += [0.0] * (self._opp_mon_size() + self.prior_encoder.size)
                continue
            sp = to_id(mon.species)
            species = [0.0] * len(self.species)
            species[self._species_idx.get(sp, self._species_idx[OTHER_SPECIES])] = 1.0
            types = [1.0 if t in mon.types else 0.0 for t in TYPES]
            stats = [mon.base_stats.get(s, 0) / 255.0 for s in BASE_STATS]
            prior_vec = self.prior_encoder.encode(belief_for(Revealed.from_pokemon(mon), self.priors))
            out += species + types + stats + self._visible_state(mon) + prior_vec.tolist()
        return out

    @staticmethod
    def _field(battle) -> List[float]:
        turn = battle.turn
        weather_start = next(iter(battle.weather.values()), None)
        out = [1.0 if w in battle.weather else 0.0 for w in WEATHERS]
        out.append(_elapsed(turn, weather_start) if weather_start is not None else 0.0)
        for f in FIELDS:
            on = f in battle.fields
            out += [float(on), _elapsed(turn, battle.fields[f]) if on else 0.0]
        for side in (battle.side_conditions, battle.opponent_side_conditions):
            for c in SIDE_CONDITIONS:
                if c not in side:
                    out += [0.0, 0.0]
                elif c in STACKABLE_CONDITIONS:  # value is the layer count
                    out += [side[c] / STACKABLE_CONDITIONS[c], 0.0]
                else:  # value is the turn it started
                    out += [1.0, _elapsed(turn, side[c])]
        return out

    # ---- public ------------------------------------------------------------- #

    def encode(self, battle) -> np.ndarray:
        parts = [
            self._own_team(battle),
            self._active_block(battle.active_pokemon),
            self._own_moves(battle),
            self._opp_team(battle),
            self._active_block(battle.opponent_active_pokemon),
            self._field(battle),
        ]
        vec = np.asarray([x for p in parts for x in p], dtype=np.float32)
        assert vec.shape == (self.size,), f"expected {self.size}, got {vec.shape}"
        return vec


# --------------------------------------------------------------------------- #
# Species vocabulary
# --------------------------------------------------------------------------- #


def build_species_vocab(priors: Mapping[str, SpeciesPrior]) -> List[str]:
    return sorted(priors) + [OTHER_SPECIES]


def load_species_vocab(path: Path = DEFAULT_SPECIES_VOCAB) -> List[str]:
    return json.loads(path.read_text())


def load_default_encoder() -> ObservationEncoder:
    from ghostbot.priors import load_default

    priors, vocab = load_default()
    if not DEFAULT_SPECIES_VOCAB.exists():
        raise FileNotFoundError(f"{DEFAULT_SPECIES_VOCAB} missing: run scripts/build_vocab.py")
    return ObservationEncoder(priors, vocab, load_species_vocab(), DEFAULT_TEAM.read_text())
