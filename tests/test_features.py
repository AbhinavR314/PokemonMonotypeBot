"""Unit tests for the observation features (step 3).

Component tests use real poke-env Pokemon/Move objects and small stand-in
battle objects. The full end-to-end vector is checked in live battles by
scripts/sanity_features.py.
"""

from types import SimpleNamespace

import pytest
from poke_env.battle import Field, Move, Pokemon, SideCondition, Status, Weather

from ghostbot.features import (
    DEFAULT_SPECIES_VOCAB,
    DEFAULT_TEAM,
    OTHER_SPECIES,
    ObservationEncoder,
    load_default_encoder,
    parse_team,
)
from ghostbot.priors import DEFAULT_VOCAB

pytestmark = pytest.mark.skipif(
    not (DEFAULT_VOCAB.exists() and DEFAULT_SPECIES_VOCAB.exists()),
    reason="run scripts/build_vocab.py",
)


@pytest.fixture(scope="module")
def enc() -> ObservationEncoder:
    return load_default_encoder()


def mon(species, **kw):
    p = Pokemon(gen=9, species=species)
    for k, v in kw.items():
        setattr(p, f"_{k}", v)
    return p


def move_block(enc, move_id, user="fluttermane", target="gholdengo"):
    feats = enc._move_features(Move(move_id, gen=9), mon(user), mon(target) if target else None)
    tail = feats[-8:]  # bp, acc, priority, pp, mult, immune, n/a, stab
    return dict(zip(["bp", "acc", "prio", "pp", "mult", "immune", "na", "stab"], tail)), feats


# ---- Team parsing and fixed slots ----------------------------------------- #


def test_team_order_is_fixed_to_file(enc):
    assert enc.own_order == [
        "fluttermane", "gholdengo", "sinistcha", "dragapult", "spectrier", "zoroarkhisui"
    ]


def test_team_moves_are_deduplicated():
    team = parse_team(DEFAULT_TEAM.read_text())
    assert len({m for t in team for m in t["moves"]}) == 21  # 24 slots, Shadow Ball x3, Hex x2


# ---- Move features --------------------------------------------------------- #


def test_super_effective_damage_move(enc):
    f, _ = move_block(enc, "shadowball", target="gholdengo")  # Ghost vs Steel/Ghost = 2x
    assert f["mult"] == pytest.approx(0.5)  # log2(2)/2
    assert f["immune"] == 0 and f["na"] == 0
    assert f["stab"] == 1.0  # Flutter Mane is Ghost/Fairy


def test_resisted_move(enc):
    f, _ = move_block(enc, "moonblast", target="gholdengo")  # Fairy vs Steel = 0.5x
    assert f["mult"] == pytest.approx(-0.5)


def test_immunity_sets_flag(enc):
    f, _ = move_block(enc, "shadowball", target="snorlax")  # Ghost vs Normal = 0x
    assert f["immune"] == 1.0 and f["mult"] == 0.0


@pytest.mark.parametrize("status_move", ["willowisp", "thunderwave"])
def test_status_moves_are_not_applicable(enc, status_move):
    # poke-env alone would call Will-O-Wisp 2x vs Gholdengo; we must not.
    f, _ = move_block(enc, status_move, target="gholdengo")
    assert f["na"] == 1.0 and f["mult"] == 0.0 and f["immune"] == 0.0 and f["stab"] == 0.0


def test_move_identity_slot(enc):
    _, feats = move_block(enc, "moonblast")
    identity = feats[: len(enc.team_moves)]
    assert identity[enc.team_moves.index("moonblast")] == 1.0 and sum(identity) == 1.0


def test_priority_scaled(enc):
    f, _ = move_block(enc, "shadowsneak", user="zoroarkhisui")
    assert f["prio"] == pytest.approx(0.2)


# ---- Opponent slots -------------------------------------------------------- #


def test_opponent_slots_use_team_preview_then_live_objects(enc):
    preview = [mon("gholdengo"), mon("skeledirge"), mon("dragapult")]
    live_dragapult = mon("dragapult", current_hp=50)
    battle = SimpleNamespace(
        teampreview_opponent_team=preview,
        opponent_team={"p2: Dragapult": live_dragapult},
    )
    slots = enc.opponent_slots(battle)
    assert [s.species if s else None for s in slots] == [
        "gholdengo", "skeledirge", "dragapult", None, None, None
    ]
    assert slots[2] is live_dragapult  # revealed state comes from the live object


def test_unknown_species_maps_to_other(enc):
    assert enc.species[-1] == OTHER_SPECIES
    assert "notapokemon" not in enc._species_idx


# ---- Field ----------------------------------------------------------------- #


def test_field_layers_and_turns(enc):
    battle = SimpleNamespace(
        turn=10,
        weather={Weather.RAINDANCE: 6},
        fields={Field.TRICK_ROOM: 8},
        side_conditions={SideCondition.SPIKES: 2, SideCondition.REFLECT: 9},
        opponent_side_conditions={SideCondition.STEALTH_ROCK: 1},
    )
    v = enc._field(battle)
    assert len(v) == enc.sizes["field"]
    from ghostbot.features import FIELDS, SIDE_CONDITIONS, WEATHERS

    nw = len(WEATHERS)
    assert v[WEATHERS.index(Weather.RAINDANCE)] == 1.0
    assert v[nw] == pytest.approx(4 / 8)  # rain started turn 6, now turn 10
    fi = nw + 1 + 2 * FIELDS.index(Field.TRICK_ROOM)
    assert v[fi : fi + 2] == [1.0, pytest.approx(2 / 8)]
    own = nw + 1 + 2 * len(FIELDS)
    si = own + 2 * SIDE_CONDITIONS.index(SideCondition.SPIKES)
    assert v[si : si + 2] == [pytest.approx(2 / 3), 0.0]  # 2 of 3 layers
    ri = own + 2 * SIDE_CONDITIONS.index(SideCondition.REFLECT)
    assert v[ri : ri + 2] == [1.0, pytest.approx(1 / 8)]
    opp = own + 2 * len(SIDE_CONDITIONS)
    sr = opp + 2 * SIDE_CONDITIONS.index(SideCondition.STEALTH_ROCK)
    assert v[sr : sr + 2] == [1.0, 1.0]  # 9 turns elapsed, capped at 1


def test_turns_elapsed_capped(enc):
    battle = SimpleNamespace(
        turn=100, weather={}, fields={}, side_conditions={}, opponent_side_conditions={}
    )
    assert all(0.0 <= x <= 1.0 for x in enc._field(battle))


# ---- Visible state --------------------------------------------------------- #


def test_visible_state_status_and_hp(enc):
    m = mon("gholdengo", status=Status.PAR, current_hp=50, max_hp=100)
    v = enc._visible_state(m)
    from ghostbot.features import STATUSES

    assert v[0] == pytest.approx(0.5)
    assert v[1 + STATUSES.index(Status.PAR)] == 1.0
    assert sum(v[1 : 1 + len(STATUSES)]) == 1.0
