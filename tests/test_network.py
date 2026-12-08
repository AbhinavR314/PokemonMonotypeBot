"""Unit tests for the action mapping and the policy/value network (step 4)."""

from types import SimpleNamespace

import pytest
import torch
from poke_env.battle import Move, Pokemon

from ghostbot.actions import N_ACTIONS, ActionMapper
from ghostbot.network import PolicyValueNet, count_parameters

TEAM = ["fluttermane", "gholdengo", "sinistcha", "dragapult", "spectrier", "zoroarkhisui"]
FLUTTER_MOVES = ["moonblast", "shadowball", "psyshock", "thunderbolt"]


def mon(species, moves=()):
    p = Pokemon(gen=9, species=species)
    for m in moves:
        p._add_move(m)
    return p


def battle(available_moves, switch_species, active_moves=FLUTTER_MOVES):
    return SimpleNamespace(
        active_pokemon=mon("fluttermane", active_moves),
        available_moves=[Move(m, gen=9) for m in available_moves],
        available_switches=[mon(s) for s in switch_species],
    )


@pytest.fixture
def mapper():
    return ActionMapper(TEAM)


# ---- Action mapping -------------------------------------------------------- #


def test_normal_turn(mapper):
    b = battle(FLUTTER_MOVES, ["gholdengo", "sinistcha", "dragapult", "spectrier", "zoroarkhisui"])
    mask = mapper.legal_mask(b)
    assert mask.tolist() == [True] * 4 + [False] + [True] * 5  # can't switch to self (4)


def test_switch_index_is_fixed_per_teammate(mapper):
    b = battle(FLUTTER_MOVES, ["gholdengo", "zoroarkhisui"])
    assert to_species(mapper.to_action(b, 5)) == "gholdengo"
    assert to_species(mapper.to_action(b, 9)) == "zoroarkhisui"
    assert not mapper.legal_mask(b)[6]  # Sinistcha not available (fainted)


def test_choice_lock_leaves_one_move(mapper):
    b = battle(["psyshock"], ["gholdengo"])
    assert mapper.legal_mask(b)[:4].tolist() == [False, False, True, False]
    assert mapper.to_action(b, 2).id == "psyshock"


def test_forced_switch_masks_all_moves(mapper):
    b = battle([], ["gholdengo", "spectrier"])
    mask = mapper.legal_mask(b)
    assert not mask[:4].any() and mask[5] and mask[8]


def test_struggle_takes_action_zero(mapper):
    b = battle(["struggle"], [])
    mask = mapper.legal_mask(b)
    assert mask.tolist() == [True] + [False] * 9
    assert mapper.to_action(b, 0).id == "struggle"


def test_illegal_action_raises(mapper):
    b = battle(["psyshock"], [])
    with pytest.raises(ValueError):
        mapper.to_action(b, 0)


def to_species(p):
    return p.species


# ---- Network --------------------------------------------------------------- #

SIZES = {"own_team": 60, "own_active": 233, "own_moves": 200,
         "opp_team": 8400, "opp_active": 233, "field": 136}


@pytest.fixture
def net():
    torch.manual_seed(0)
    return PolicyValueNet(SIZES)


def test_shapes(net):
    obs = torch.randn(5, net.obs_size)
    logits, value = net(obs)
    assert logits.shape == (5, N_ACTIONS) and value.shape == (5,)


def test_parameter_count_is_small(net):
    assert count_parameters(net) < 700_000


def test_masked_actions_have_zero_probability(net):
    obs = torch.randn(3, net.obs_size)
    mask = torch.zeros(3, N_ACTIONS, dtype=torch.bool)
    mask[:, [2, 5]] = True
    logits, _ = net(obs)
    dist = net.masked_distribution(logits, mask)
    assert torch.all(dist.probs[~mask] == 0)
    assert torch.allclose(dist.probs.sum(-1), torch.ones(3))
    for _ in range(50):
        assert mask.gather(1, dist.sample().unsqueeze(1)).all()


def test_opponent_encoder_is_shared(net):
    # The same Pokemon vector in slot 0 or slot 3 gets the same 64-d summary.
    per = net.per_opp
    x = torch.randn(1, per)
    obs = torch.zeros(1, net.obs_size)
    start = SIZES["own_team"] + SIZES["own_active"] + SIZES["own_moves"]
    obs[0, start : start + per] = x
    obs[0, start + 3 * per : start + 4 * per] = x
    enc = net.opp_encoder(obs[0, start : start + 6 * per].reshape(6, per))
    assert torch.allclose(enc[0], enc[3])


def test_gradients_flow_to_all_parts(net):
    obs = torch.randn(4, net.obs_size)
    logits, value = net(obs)
    (logits.sum() + value.sum()).backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
