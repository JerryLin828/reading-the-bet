"""Controlled histories and test hands, for simulations and (later) the experiment."""

from __future__ import annotations

import numpy as np

from .evaluator import FLUSH, HIGH_CARD, PAIR, STRAIGHT
from .game import BET, CHECK, deal
from .inference import TestHand
from .opponent import STRONG, WEAK, PastHand, find_past_hand
from .strength import get_tables


def controlled_history(rng: np.random.Generator, n: int, n_bet: int, bets_strong: bool) -> list[PastHand]:
    """n shown hands: n_bet where the opponent bet both rounds, the rest checked.

    bets_strong=True: bets come with strong hands and checks with weak ones
    (an honest value bettor). False: the reverse (a bluffer). Order is shuffled.
    """
    bet_k, check_k = (STRONG, WEAK) if bets_strong else (WEAK, STRONG)
    hands = [find_past_hand(rng, bet_k, bet_k, (BET, BET)) for _ in range(n_bet)]
    hands += [find_past_hand(rng, check_k, check_k, (CHECK, CHECK)) for _ in range(n - n_bet)]
    order = rng.permutation(n)
    return [hands[i] for i in order]


def bluffer_history(rng: np.random.Generator, n: int, n_bet: int, bluff_share: float) -> list[PastHand]:
    """A more realistic bluffer than controlled_history(bets_strong=False).

    Of the n_bet hands where the opponent bet both rounds, round(bluff_share *
    n_bet) were weak (bluffs) and the rest strong (value bets). Every check was
    a weak hand, so strong hands are never slow-played. bluff_share = 0 gives
    the honest opponent A; larger values give a looser bluffer with the same
    betting frequency.
    """
    n_bluff = int(np.floor(bluff_share * n_bet + 0.5))  # round half up, so 1 bet at 50% is a bluff
    hands = [find_past_hand(rng, WEAK, WEAK, (BET, BET)) for _ in range(n_bluff)]
    hands += [find_past_hand(rng, STRONG, STRONG, (BET, BET)) for _ in range(n_bet - n_bluff)]
    hands += [find_past_hand(rng, WEAK, WEAK, (CHECK, CHECK)) for _ in range(n - n_bet)]
    order = rng.permutation(n)
    return [hands[i] for i in order]


# The three opponents compared in the study. All bet equally often; they differ
# only in which hands they bet.
C_BLUFF_SHARE = 0.5
OPPONENTS = {
    "A": "bets strong hands, checks weak ones (honest value bettor)",
    "B": "bets weak hands, checks strong ones (bluffs and slow-plays)",
    "C": "bets strong hands and some weak ones, checks weak ones (realistic bluffer)",
}


def opponent_history(rng: np.random.Generator, kind: str, n: int, n_bet: int) -> list[PastHand]:
    if kind == "A":
        return controlled_history(rng, n, n_bet, True)
    if kind == "B":
        return controlled_history(rng, n, n_bet, False)
    if kind == "C":
        return bluffer_history(rng, n, n_bet, C_BLUFF_SHARE)
    raise ValueError(f"unknown opponent {kind!r}")


def abc_histories(rng: np.random.Generator, n: int) -> dict[str, list[PastHand]]:
    """Opponents A, B and C, each betting in half of n hands."""
    return {k: opponent_history(rng, k, n, n // 2) for k in OPPONENTS}


def ab_histories(rng: np.random.Generator, n: int) -> tuple[list[PastHand], list[PastHand]]:
    """Opponents A (bets strong hands) and B (bets weak hands), each betting in half of n hands."""
    return controlled_history(rng, n, n // 2, True), controlled_history(rng, n, n // 2, False)


HAND_KINDS = {
    # kind: (allowed hand categories, strength range once the shared card is out)
    "high": ((HIGH_CARD,), (0.45, 0.65)),      # middling: the decision depends on reading the opponent
    "pair": ((PAIR,), (0.0, 0.9)),            # low to middle pairs; top pairs are near-certain winners
    "big": ((FLUSH, STRAIGHT), (0.0, 1.0)),    # mostly for variety
}


def sample_test_hand(rng: np.random.Generator, kind: str, actions: tuple[str, str]) -> TestHand:
    """One observer hand of a given kind (see HAND_KINDS)."""
    t = get_tables()
    categories, (lo, hi) = HAND_KINDS[kind]
    while True:
        d = deal(rng)
        own = d.private[1]
        if t["categories"][own[0], own[1], d.shared] in categories \
                and lo <= t["round2"][own[0], own[1], d.shared] <= hi:
            return TestHand(own, d.shared, actions)


def sample_test_hands(
    rng: np.random.Generator, n: int, strength_range: tuple[float, float] = (0.4, 0.75),
    actions: tuple[str, str] = (BET, BET),
) -> list[TestHand]:
    """Observer hands of middling strength (once the shared card is out), so the
    call/fold decision depends on reading the opponent."""
    t = get_tables()
    out = []
    while len(out) < n:
        d = deal(rng)
        own = d.private[1]
        s = t["round2"][own[0], own[1], d.shared]
        if strength_range[0] <= s <= strength_range[1]:
            out.append(TestHand(own, d.shared, actions))
    return out
