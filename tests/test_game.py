import itertools

import numpy as np
import pytest

from bluff.cards import cards
from bluff.game import BET, CALL, CHECK, FOLD, Deal, State, all_action_sequences, deal


def play(d: Deal, *actions: str) -> State:
    s = State(d)
    for a in actions:
        s = s.apply(a)
    return s


# P0: Kc Kd (pair of kings with the 2h), P1: Ac Qd (ace high).
STRONG0 = Deal(private=(cards("Kc Kd"), cards("Ac Qd")), shared=cards("2h")[0])


def test_action_sequences():
    seqs = all_action_sequences()
    # Round 1: 3 ways to continue and 2 ways to fold; round 2: 5 endings each.
    assert len(seqs) == 3 * 5 + 2
    assert ((BET, FOLD),) in seqs
    assert ((CHECK, BET, CALL), (BET, CALL)) in seqs


def test_acting_player_and_legal_actions():
    s = State(STRONG0)
    assert s.current_player == 0 and s.legal_actions() == (CHECK, BET)
    s = s.apply(CHECK)
    assert s.current_player == 1 and s.legal_actions() == (CHECK, BET)
    s = s.apply(BET)
    assert s.current_player == 0 and s.legal_actions() == (FOLD, CALL)
    s = s.apply(CALL)
    assert s.round == 1 and s.current_player == 0  # P0 acts first again


@pytest.mark.parametrize("actions,expected", [
    ((CHECK, CHECK, CHECK, CHECK), (1, -1)),        # pot 2
    ((BET, CALL, BET, CALL), (7, -7)),              # 1 + 2 + 4 each
    ((BET, FOLD), (1, -1)),
    ((CHECK, BET, FOLD), (-1, 1)),
    ((BET, CALL, CHECK, BET, FOLD), (-3, 3)),       # P0 folds in round 2 after paying 1 + 2
    ((CHECK, CHECK, BET, CALL), (5, -5)),
])
def test_returns(actions, expected):
    s = play(STRONG0, *actions)
    assert s.is_terminal
    assert s.returns() == expected


def test_tie_splits_pot():
    d = Deal(private=(cards("Kc 9d"), cards("Ks 9h")), shared=cards("2c")[0])
    assert play(d, BET, CALL, CHECK, CHECK).returns() == (0, 0)


def test_zero_sum_and_terminal_everywhere():
    rng = np.random.default_rng(0)
    seqs = all_action_sequences()
    for _ in range(200):
        d = deal(rng)
        for seq in seqs:
            s = play(d, *itertools.chain.from_iterable(seq))
            assert s.is_terminal and s.legal_actions() == ()
            r = s.returns()
            assert r[0] + r[1] == 0


def test_illegal_actions_rejected():
    with pytest.raises(ValueError):
        State(STRONG0).apply(CALL)
    with pytest.raises(ValueError):
        play(STRONG0, BET, FOLD).apply(CHECK)
    with pytest.raises(ValueError):
        Deal(private=(cards("Kc Kd"), cards("Kc Qd")), shared=cards("2h")[0])


def test_no_private_card_leakage():
    s = play(STRONG0, CHECK)
    obs = s.observation(1)
    assert obs.private == STRONG0.private[1]
    assert obs.opponent_private is None
    assert obs.shared is None  # shared card not revealed until round 2
    s = s.apply(CHECK)
    assert s.observation(0).shared == STRONG0.shared
    assert s.observation(0).opponent_private is None
    # A fold never reveals the folded hand.
    assert play(STRONG0, BET, CALL, BET, FOLD).observation(0).opponent_private is None
    # A showdown does.
    assert play(STRONG0, BET, CALL, BET, CALL).observation(0).opponent_private == STRONG0.private[1]


def test_legal_actions_only_for_acting_player():
    s = State(STRONG0)
    assert s.observation(0).legal_actions == (CHECK, BET)
    assert s.observation(1).legal_actions == ()
