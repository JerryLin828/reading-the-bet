"""Controlled histories and test hands, for simulations and (later) the experiment."""

from __future__ import annotations

import numpy as np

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


def ab_histories(rng: np.random.Generator, n: int) -> tuple[list[PastHand], list[PastHand]]:
    """Opponents A (bets strong hands) and B (bets weak hands), each betting in half of n hands."""
    return controlled_history(rng, n, n // 2, True), controlled_history(rng, n, n // 2, False)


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
