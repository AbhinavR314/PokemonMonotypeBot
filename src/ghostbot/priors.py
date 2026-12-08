"""Usage-stat priors for unrevealed opponent information.

Three parts, each usable on its own:

1. Loader   - `load_species_priors` turns a Smogon chaos JSON into per-species
              probability tables; `build_vocab` picks the vector slots.
2. Tracker  - `belief_for` applies the update rule to what has been revealed.
3. Encoder  - `Encoder` turns a belief into a fixed-size vector.

Update rule (learner's design, with approved AI additions):
- Revealed moves / item / ability are certain (1.0).
- Unrevealed moves keep their usage share, rescaled so they fill the remaining
  move slots (expected total minus revealed). The scale factor is always <= 1
  (a revealed move fills a whole slot but removes only its own prior from the
  pool), so unrevealed moves can only go down; the 1.0 cap is just a guard.
- An item removed in battle (Knock Off, eaten berry) is "no item" = 1.0.
- A species missing from the stats gets an all-zero prior plus a flag.
- Illusion is out of scope: we trust poke-env's idea of which Pokemon it is.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Set

import numpy as np

OTHER = "<other>"
NO_ITEM = "<none>"
UNKNOWN_ITEM = "unknown_item"  # poke-env's value for an item not yet revealed

# Smogon's own names for "no item" and "empty move slot".
_STATS_NO_ITEM = "nothing"
_STATS_EMPTY_MOVE = ""


def to_id(name: str) -> str:
    """Same id format Showdown and poke-env use: lowercase alphanumerics."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


# --------------------------------------------------------------------------- #
# 1. Loader
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SpeciesPrior:
    """Usage probabilities for one species. Moves are per-move marginals (they
    sum to roughly 4); items and abilities each sum to roughly 1."""

    moves: Dict[str, float]
    items: Dict[str, float]  # NO_ITEM stands for Smogon's "nothing"
    abilities: Dict[str, float]

    @property
    def expected_move_count(self) -> float:
        return sum(self.moves.values())


def load_species_priors(stats: Mapping) -> Dict[str, SpeciesPrior]:
    """Turn a chaos JSON (already parsed) into {species_id: SpeciesPrior}.

    Counts are divided by the species' total team weight, which is the sum of
    its ability weights (every team has exactly one ability per Pokemon).
    Tera types are ignored: Tera is banned in Gen 9 Monotype.
    """
    priors: Dict[str, SpeciesPrior] = {}
    for species, entry in stats["data"].items():
        total = sum(entry["Abilities"].values())
        if total <= 0:
            continue
        moves = {
            m: w / total for m, w in entry["Moves"].items() if m != _STATS_EMPTY_MOVE
        }
        items = {
            (NO_ITEM if i == _STATS_NO_ITEM else i): w / total
            for i, w in entry["Items"].items()
        }
        abilities = {a: w / total for a, w in entry["Abilities"].items()}
        priors[to_id(species)] = SpeciesPrior(moves, items, abilities)
    return priors


@dataclass(frozen=True)
class Vocab:
    """The fixed slot order of the encoded vector. Saved to disk so slot i
    means the same thing in every run."""

    moves: List[str]  # ends with OTHER
    items: List[str]  # ends with NO_ITEM, OTHER
    abilities: List[str]  # ends with OTHER

    def to_json(self) -> dict:
        return {"moves": self.moves, "items": self.items, "abilities": self.abilities}

    @classmethod
    def from_json(cls, d: Mapping) -> "Vocab":
        return cls(list(d["moves"]), list(d["items"]), list(d["abilities"]))


def build_vocab(priors: Mapping[str, SpeciesPrior], threshold: float = 0.01) -> Vocab:
    """Keep every move/item/ability that some species uses at >= threshold."""

    def keep(tables: Iterable[Dict[str, float]], exclude: Set[str]) -> List[str]:
        names = {n for t in tables for n, p in t.items() if p >= threshold}
        return sorted(names - exclude)

    ps = list(priors.values())
    moves = keep((p.moves for p in ps), set()) + [OTHER]
    items = keep((p.items for p in ps), {NO_ITEM}) + [NO_ITEM, OTHER]
    abilities = keep((p.abilities for p in ps), set()) + [OTHER]
    return Vocab(moves, items, abilities)


def save_vocab(vocab: Vocab, path: Path) -> None:
    path.write_text(json.dumps(vocab.to_json(), indent=1))


def load_vocab(path: Path) -> Vocab:
    return Vocab.from_json(json.loads(path.read_text()))


# --------------------------------------------------------------------------- #
# 2. Belief tracker
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Revealed:
    """What has been seen of one opponent Pokemon."""

    species: str
    moves: Set[str]
    item: Optional[str]  # UNKNOWN_ITEM, an item id, or None if removed
    ability: Optional[str]  # None if not known

    @classmethod
    def from_pokemon(cls, pokemon) -> "Revealed":
        """Read a poke-env Pokemon. Its item is 'unknown_item' until revealed,
        the item id once revealed, and None after it is removed."""
        item = pokemon.item
        if item == "":
            item = None
        return cls(
            species=to_id(pokemon.species),
            moves=set(pokemon.moves.keys()),
            item=item,
            ability=pokemon.ability,
        )


@dataclass(frozen=True)
class Belief:
    moves: Dict[str, float]
    items: Dict[str, float]
    abilities: Dict[str, float]
    no_stats: bool  # True if the species is missing from the usage stats


def belief_for(revealed: Revealed, priors: Mapping[str, SpeciesPrior]) -> Belief:
    prior = priors.get(revealed.species)
    no_stats = prior is None

    # Moves: revealed are certain; the rest fill the remaining expected slots.
    moves = {m: 1.0 for m in revealed.moves}
    if prior is not None:
        unrevealed = {m: p for m, p in prior.moves.items() if m not in revealed.moves}
        remaining = max(prior.expected_move_count - len(revealed.moves), 0.0)
        mass = sum(unrevealed.values())
        scale = remaining / mass if mass > 0 else 0.0
        for m, p in unrevealed.items():
            if p * scale > 0:
                moves[m] = min(p * scale, 1.0)

    # Item: unknown -> prior; removed -> no item; revealed -> certain.
    if revealed.item is None:
        items = {NO_ITEM: 1.0}
    elif revealed.item == UNKNOWN_ITEM:
        items = dict(prior.items) if prior is not None else {}
    else:
        items = {revealed.item: 1.0}

    # Ability: known -> certain; otherwise prior.
    if revealed.ability:
        abilities = {revealed.ability: 1.0}
    else:
        abilities = dict(prior.abilities) if prior is not None else {}

    return Belief(moves, items, abilities, no_stats)


# --------------------------------------------------------------------------- #
# 3. Encoder
# --------------------------------------------------------------------------- #


class Encoder:
    """Belief -> fixed-size float32 vector:
    [moves (len vocab.moves) | items (len vocab.items) | abilities | no_stats flag]

    Anything outside the vocabulary is added into that category's OTHER slot.
    For moves, OTHER is an expected count of rare moves, so it can exceed 1.
    """

    def __init__(self, vocab: Vocab):
        self.vocab = vocab
        self._move_idx = {m: i for i, m in enumerate(vocab.moves)}
        self._item_idx = {m: i for i, m in enumerate(vocab.items)}
        self._abil_idx = {m: i for i, m in enumerate(vocab.abilities)}
        self.size = len(vocab.moves) + len(vocab.items) + len(vocab.abilities) + 1

    @staticmethod
    def _fill(out: np.ndarray, probs: Mapping[str, float], index: Mapping[str, int]):
        other = index[OTHER]
        for name, p in probs.items():
            out[index.get(name, other)] += p

    def encode(self, belief: Belief) -> np.ndarray:
        nm, ni, na = len(self.vocab.moves), len(self.vocab.items), len(self.vocab.abilities)
        vec = np.zeros(self.size, dtype=np.float32)
        self._fill(vec[:nm], belief.moves, self._move_idx)
        self._fill(vec[nm : nm + ni], belief.items, self._item_idx)
        self._fill(vec[nm + ni : nm + ni + na], belief.abilities, self._abil_idx)
        vec[-1] = 1.0 if belief.no_stats else 0.0
        return vec

    def encode_team(self, opponent_team, priors: Mapping[str, SpeciesPrior]) -> np.ndarray:
        """Encode up to 6 poke-env Pokemon (in the order poke-env lists them),
        padding missing slots with zeros. Shape: (6, size)."""
        out = np.zeros((6, self.size), dtype=np.float32)
        for slot, mon in enumerate(list(opponent_team.values())[:6]):
            out[slot] = self.encode(belief_for(Revealed.from_pokemon(mon), priors))
        return out


# --------------------------------------------------------------------------- #
# Convenience
# --------------------------------------------------------------------------- #

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATS = ROOT / "data" / "stats" / "gen9monotype-0-2026-11.json"
DEFAULT_VOCAB = ROOT / "data" / "vocab.json"


def load_default(stats_path: Path = DEFAULT_STATS, vocab_path: Path = DEFAULT_VOCAB):
    """Load the saved snapshot and vocabulary. Run scripts/build_vocab.py once
    first; the vocabulary is never rebuilt silently."""
    priors = load_species_priors(json.loads(stats_path.read_text()))
    if not vocab_path.exists():
        raise FileNotFoundError(f"{vocab_path} missing: run scripts/build_vocab.py")
    return priors, load_vocab(vocab_path)
