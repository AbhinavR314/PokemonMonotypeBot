"""Unit tests for the usage-stat priors (step 2).

Most tests use a tiny hand-written stats file so the expected numbers are easy
to check by hand. The last group loads the real snapshot.
"""

import json

import numpy as np
import pytest
from poke_env.battle import Pokemon

from ghostbot.priors import (
    DEFAULT_STATS,
    DEFAULT_VOCAB,
    NO_ITEM,
    OTHER,
    UNKNOWN_ITEM,
    Encoder,
    Revealed,
    belief_for,
    build_vocab,
    load_species_priors,
    load_vocab,
)

# 100 teams of "Testmon". Moves sum to 400 (4 per team); one rare move at 0.5%.
FAKE_STATS = {
    "data": {
        "Testmon": {
            "Abilities": {"goodasgold": 100},
            "Items": {"leftovers": 60, "choicescarf": 30, "nothing": 10},
            "Moves": {
                "makeitrain": 90,
                "recover": 80,
                "shadowball": 70,
                "nastyplot": 60,
                "thunderwave": 50,
                "hex": 49.5,
                "trick": 0.5,
            },
            "Tera Types": {"steel": 100},
        }
    }
}


@pytest.fixture
def priors():
    return load_species_priors(FAKE_STATS)


def reveal(moves=(), item=UNKNOWN_ITEM, ability=None, species="testmon"):
    return Revealed(species=species, moves=set(moves), item=item, ability=ability)


# ---- Loader ---------------------------------------------------------------- #


def test_loader_normalises_by_team_count(priors):
    p = priors["testmon"]
    assert p.moves["makeitrain"] == pytest.approx(0.9)
    assert p.items["leftovers"] == pytest.approx(0.6)
    assert p.items[NO_ITEM] == pytest.approx(0.1)  # Smogon "nothing" -> no item
    assert p.expected_move_count == pytest.approx(4.0)


def test_vocab_threshold_and_special_slots(priors):
    vocab = build_vocab(priors, threshold=0.01)
    assert "trick" not in vocab.moves  # 0.5% < 1%
    assert vocab.moves[-1] == OTHER
    assert vocab.items[-2:] == [NO_ITEM, OTHER]
    assert vocab.abilities[-1] == OTHER


# ---- Belief tracker -------------------------------------------------------- #


def test_nothing_revealed_is_the_prior(priors):
    b = belief_for(reveal(), priors)
    assert b.moves["makeitrain"] == pytest.approx(0.9)
    assert sum(b.moves.values()) == pytest.approx(4.0)
    assert b.items == pytest.approx(priors["testmon"].items)
    assert not b.no_stats


def test_one_revealed_move_rescales_the_rest(priors):
    b = belief_for(reveal(moves={"makeitrain"}), priors)
    assert b.moves["makeitrain"] == 1.0
    # Remaining 3.1 of mass must fill 3 slots: scale = 3 / 3.1.
    assert b.moves["recover"] == pytest.approx(0.8 * 3 / 3.1)
    assert sum(b.moves.values()) == pytest.approx(4.0)


@pytest.mark.parametrize(
    "revealed",
    [{"trick"}, {"thunderwave", "hex", "nastyplot"}, {"makeitrain"}, {"spore"}],
)
def test_rescaling_never_raises_unrevealed_moves(priors, revealed):
    # Each revealed move uses a whole slot but removes only its own prior
    # (<= 1) from the pool, so the scale factor is always <= 1. Unrevealed
    # moves can only go down, never above their prior or 1.0.
    prior = priors["testmon"].moves
    b = belief_for(reveal(moves=revealed), priors)
    for m, p in b.moves.items():
        if m not in revealed:
            assert 0.0 <= p <= prior[m] + 1e-9


def test_four_revealed_moves_zero_the_rest(priors):
    revealed = {"makeitrain", "recover", "shadowball", "nastyplot"}
    b = belief_for(reveal(moves=revealed), priors)
    assert {m for m, p in b.moves.items() if p > 0} == revealed


def test_revealed_item_is_certain(priors):
    b = belief_for(reveal(item="choicescarf"), priors)
    assert b.items == {"choicescarf": 1.0}


def test_removed_item_is_no_item(priors):
    b = belief_for(reveal(item=None), priors)
    assert b.items == {NO_ITEM: 1.0}


def test_unknown_species_gives_empty_prior_and_flag(priors):
    b = belief_for(reveal(species="missingno"), priors)
    assert b.no_stats
    assert b.moves == {} and b.items == {} and b.abilities == {}


# ---- Encoder --------------------------------------------------------------- #


def test_out_of_vocab_reveal_goes_to_other(priors):
    vocab = build_vocab(priors)
    enc = Encoder(vocab)
    vec = enc.encode(belief_for(reveal(moves={"trick"}), priors))
    assert vec[vocab.moves.index(OTHER)] == pytest.approx(1.0)
    assert vec.shape == (enc.size,)


def test_flag_is_last_entry(priors):
    enc = Encoder(build_vocab(priors))
    assert enc.encode(belief_for(reveal(species="missingno"), priors))[-1] == 1.0
    assert enc.encode(belief_for(reveal(), priors))[-1] == 0.0


# ---- poke-env adapter ------------------------------------------------------ #


def test_reads_poke_env_item_states():
    mon = Pokemon(gen=9, species="gholdengo")
    assert Revealed.from_pokemon(mon).item == UNKNOWN_ITEM
    mon.item = "airballoon"
    assert Revealed.from_pokemon(mon).item == "airballoon"
    mon.end_item("airballoon")  # e.g. popped or knocked off
    assert Revealed.from_pokemon(mon).item is None


# ---- Real snapshot --------------------------------------------------------- #


@pytest.mark.skipif(not DEFAULT_VOCAB.exists(), reason="run scripts/build_vocab.py")
def test_real_snapshot_gholdengo():
    real = load_species_priors(json.loads(DEFAULT_STATS.read_text()))
    vocab = load_vocab(DEFAULT_VOCAB)
    g = real["gholdengo"]
    assert g.abilities == pytest.approx({"goodasgold": 1.0})
    assert 3.5 < g.expected_move_count <= 4.0001

    b = belief_for(reveal(species="gholdengo", moves={"makeitrain"}), real)
    assert b.moves["makeitrain"] == 1.0
    assert sum(b.moves.values()) == pytest.approx(g.expected_move_count, abs=0.05)
    vec = Encoder(vocab).encode(b)
    assert np.isfinite(vec).all() and vec.min() >= 0.0
