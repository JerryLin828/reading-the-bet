"""Three-card hand evaluation, ranked like Three Card Poker.

Straight flush > three of a kind > straight > flush > pair > high card.
A-2-3 is the lowest straight and Q-K-A the highest.
"""

from functools import lru_cache

from .cards import rank, suit

HIGH_CARD, PAIR, FLUSH, STRAIGHT, TRIPS, STRAIGHT_FLUSH = range(6)
CATEGORY_NAMES = ("high card", "pair", "flush", "straight", "three of a kind", "straight flush")


def category_and_tiebreak(c1: int, c2: int, c3: int) -> tuple[int, tuple[int, ...]]:
    ranks = sorted((rank(c1), rank(c2), rank(c3)), reverse=True)
    is_flush = suit(c1) == suit(c2) == suit(c3)
    distinct = len(set(ranks))
    straight_high = None
    if distinct == 3:
        if ranks[0] - ranks[2] == 2:
            straight_high = ranks[0]
        elif ranks == [14, 3, 2]:
            straight_high = 3

    if straight_high is not None and is_flush:
        return STRAIGHT_FLUSH, (straight_high,)
    if distinct == 1:
        return TRIPS, (ranks[0],)
    if straight_high is not None:
        return STRAIGHT, (straight_high,)
    if is_flush:
        return FLUSH, tuple(ranks)
    if distinct == 2:
        pair = ranks[1]  # the middle rank always belongs to the pair
        kicker = ranks[0] if ranks[0] != pair else ranks[2]
        return PAIR, (pair, kicker)
    return HIGH_CARD, tuple(ranks)


@lru_cache(maxsize=None)
def _score_sorted(c1: int, c2: int, c3: int) -> int:
    category, tiebreak = category_and_tiebreak(c1, c2, c3)
    padded = tiebreak + (0,) * (3 - len(tiebreak))
    return ((category * 15 + padded[0]) * 15 + padded[1]) * 15 + padded[2]


def score(c1: int, c2: int, c3: int) -> int:
    """Higher is better; equal scores tie. Order of the cards does not matter."""
    return _score_sorted(*sorted((c1, c2, c3)))


def category(c1: int, c2: int, c3: int) -> int:
    return category_and_tiebreak(c1, c2, c3)[0]
