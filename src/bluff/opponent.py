"""Opponent betting styles and hand simulation.

An opponent's style is two numbers that persist across hands:
  b = P(bet | weak hand)    -- bluffing tendency
  v = P(bet | strong hand)  -- value-betting tendency
Medium hands bet with probability (b + v) / 2.

Hand strength (probability of beating a random hand) is bucketed into
weak (< 1/3), medium, and strong (> 2/3), using the round-1 table before the
shared card and the round-2 table after it.

In the study the opponent always acts first, and the other player always
checks back or calls, so every hand reaches showdown. The opponent therefore
never faces a bet, and only b and v matter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .game import BET, CALL, CHECK, Deal, State, deal
from .strength import get_tables

WEAK, MEDIUM, STRONG = 0, 1, 2
BUCKET_EDGES = (1 / 3, 2 / 3)


@dataclass(frozen=True)
class Style:
    b: float  # P(bet | weak)
    v: float  # P(bet | strong)

    def bet_prob(self, bucket: int) -> float:
        return (self.b, (self.b + self.v) / 2, self.v)[bucket]


def bucket(strength: float) -> int:
    return WEAK if strength < BUCKET_EDGES[0] else MEDIUM if strength <= BUCKET_EDGES[1] else STRONG


def strength(cards: tuple[int, int], shared: int | None) -> float:
    t = get_tables()
    return float(t["round1"][cards] if shared is None else t["round2"][cards[0], cards[1], shared])


@dataclass(frozen=True)
class PastHand:
    """One completed hand as the observer sees it after the showdown."""

    opponent_cards: tuple[int, int]
    other_cards: tuple[int, int]
    shared: int
    opponent_actions: tuple[str, str]  # opponent's first action in each round

    @property
    def buckets(self) -> tuple[int, int]:
        return (bucket(strength(self.opponent_cards, None)),
                bucket(strength(self.opponent_cards, self.shared)))


def play_hand(style: Style, d: Deal, rng: np.random.Generator) -> PastHand:
    """Opponent is player 0; the other player checks back or calls."""
    s = State(d)
    actions = []
    for rnd in range(2):
        shared = None if rnd == 0 else d.shared
        p = style.bet_prob(bucket(strength(d.private[0], shared)))
        a = BET if rng.random() < p else CHECK
        actions.append(a)
        s = s.apply(a).apply(CALL if a == BET else CHECK)
    assert s.is_showdown
    return PastHand(d.private[0], d.private[1], d.shared, (actions[0], actions[1]))


def simulate_history(style: Style, n: int, rng: np.random.Generator) -> list[PastHand]:
    return [play_hand(style, deal(rng), rng) for _ in range(n)]


def find_past_hand(
    rng: np.random.Generator, k1: int, k2: int, actions: tuple[str, str], max_tries: int = 20_000,
) -> PastHand:
    """A random deal whose opponent cards fall in strength buckets (k1, k2),
    played with the given opponent actions. Used to build controlled histories."""
    for _ in range(max_tries):
        d = deal(rng)
        h = PastHand(d.private[0], d.private[1], d.shared, actions)
        if h.buckets == (k1, k2):
            return h
    raise ValueError(f"no hand with buckets {(k1, k2)} found in {max_tries} deals")
