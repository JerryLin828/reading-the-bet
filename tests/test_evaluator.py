from collections import Counter
from itertools import combinations

from bluff.cards import cards
from bluff.evaluator import (
    CATEGORY_NAMES, FLUSH, HIGH_CARD, PAIR, STRAIGHT, STRAIGHT_FLUSH, TRIPS, category, score,
)


def test_category_counts_match_enumeration():
    counts = Counter(category(*h) for h in combinations(range(52), 3))
    assert counts == {
        STRAIGHT_FLUSH: 48, TRIPS: 52, STRAIGHT: 720, FLUSH: 1096, PAIR: 3744, HIGH_CARD: 16440,
    }


def test_category_order():
    hands = ["4h 5h 6h", "7c 7d 7s", "4c 5d 6h", "2s 9s Js", "Kc Kd 2h", "Ac Qd 9h"]
    scores = [score(*cards(h)) for h in hands]
    assert scores == sorted(scores, reverse=True)


def test_ace_low_and_high_straights():
    assert category(*cards("Ac 2d 3h")) == STRAIGHT
    assert category(*cards("Qc Kd Ah")) == STRAIGHT
    assert category(*cards("Kc Ad 2h")) == HIGH_CARD  # no wraparound
    assert score(*cards("Ac 2d 3h")) < score(*cards("2c 3d 4h"))  # A-2-3 is the lowest straight
    assert score(*cards("Qc Kd Ah")) > score(*cards("Jc Qd Kh"))


def test_tiebreaks():
    assert score(*cards("Kc Kd 3h")) > score(*cards("Qc Qd Ah"))  # pair rank first
    assert score(*cards("Kc Kd 9h")) > score(*cards("Ks Kh 8d"))  # then kicker
    assert score(*cards("Ac 9d 2h")) > score(*cards("Kc Qd 9h"))  # high card: ace first
    assert score(*cards("Ac 9d 3h")) > score(*cards("As 9h 2c"))  # third card decides
    assert score(*cards("Ac 9d 2h")) == score(*cards("As 9h 2c"))  # suits never break ties


def test_order_of_cards_does_not_matter():
    for h in [cards("Ac 2d 3h"), cards("Kc Kd 3h"), cards("2s 9s Js")]:
        assert score(*h) == score(h[2], h[0], h[1])


def test_category_names():
    assert CATEGORY_NAMES[category(*cards("2s 9s Js"))] == "flush"
