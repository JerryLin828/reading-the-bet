from itertools import combinations

import numpy as np
import pytest

from bluff.cards import cards
from bluff.evaluator import score
from bluff.strength import N_OPPONENT_HANDS, score_and_category_tables, strength_tables


@pytest.fixture(scope="module")
def tables():
    scores, cats = score_and_category_tables()
    round1, round2 = strength_tables(scores)
    return scores, cats, round1, round2


def r1(tables, hand):
    a, b = cards(hand)
    return tables[2][a, b]


def r2(tables, hand, shared):
    a, b = cards(hand)
    return tables[3][a, b, cards(shared)[0]]


def test_round2_matches_brute_force(tables):
    rng = np.random.default_rng(1)
    for _ in range(5):
        a, b, s = rng.choice(52, 3, replace=False)
        mine = score(a, b, s)
        rest = [c for c in range(52) if c not in (a, b, s)]
        opp = [score(x, y, s) for x, y in combinations(rest, 2)]
        assert len(opp) == N_OPPONENT_HANDS
        expected = (sum(mine > o for o in opp) + 0.5 * sum(mine == o for o in opp)) / len(opp)
        assert tables[3][a, b, s] == pytest.approx(expected)


def test_invalid_entries_and_symmetry(tables):
    _, _, round1, round2 = tables
    assert np.isnan(round1[5, 5]) and np.isnan(round2[5, 6, 5])
    assert np.allclose(round1, round1.T, equal_nan=True)
    assert np.allclose(round2, round2.transpose(1, 0, 2), equal_nan=True)


def test_average_strength_is_one_half(tables):
    # Against a random opponent, an average random hand wins exactly half the time.
    assert np.nanmean(tables[2]) == pytest.approx(0.5)


def test_known_values(tables):
    assert r2(tables, "Qh Kh", "Ah") == 1.0          # best possible hand
    assert r2(tables, "Ac Ad", "As") > 0.99          # trips lose only to straight flushes
    assert r1(tables, "Ac Ad") > r1(tables, "Ac Kd") > r1(tables, "7c 2d")
    assert r1(tables, "Kh Qh") > r1(tables, "Kc Qd")  # suited cards can make flushes
