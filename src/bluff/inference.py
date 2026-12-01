"""Exact Bayesian inference over the opponent's style and current hand (Python reference).

Style (b, v) lives on a grid with independent Beta priors. Past hands are
always shown, so each contributes a known strength bucket per round; their
likelihood only needs bet/check counts per bucket.

For the current (test) hand the observer knows their own two cards, the shared
card, and the opponent's action in each round. The opponent's hand is one of
the 1,176 pairs not using those three cards, uniform a priori. Hands are
grouped by (round-1 bucket, round-2 bucket, hand category, outcome vs. the
observer), which is exact because the likelihood depends only on the buckets.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.stats import beta as beta_dist

from .evaluator import FLUSH, PAIR
from .game import BET
from .opponent import WEAK, PastHand, bucket
from .strength import get_tables

GRID = np.round(np.arange(0.025, 1.0, 0.05), 3)  # 20 values per parameter
HAND_CLASSES = ("high card", "pair", "flush or better")
WIN, TIE, LOSE = 0, 1, 2


@dataclass(frozen=True)
class Prior:
    b: tuple[float, float] = (2.0, 5.0)  # bluffs are usually rare (mean 0.29)
    v: tuple[float, float] = (5.0, 2.0)  # strong hands usually bet (mean 0.71)


@dataclass(frozen=True)
class TestHand:
    __test__ = False  # not a pytest test class

    own: tuple[int, int]
    shared: int
    opponent_actions: tuple[str, str]


@dataclass(frozen=True)
class HandGroup:
    k1: int
    k2: int
    hand_class: int
    outcome: int
    count: int


@dataclass
class Posterior:
    b_marginal: np.ndarray
    v_marginal: np.ndarray
    hand_class: np.ndarray       # P(high card, pair, flush or better)
    outcome: np.ndarray          # P(observer wins, ties, loses)
    joint_theta: np.ndarray = field(repr=False)  # (20, 20) over (b, v)
    # The opponent-hand groups of the test hand and their posterior probabilities.
    groups: tuple = field(default=(), repr=False)
    group_probs: np.ndarray | None = field(default=None, repr=False)

    @property
    def b_mean(self) -> float:
        return float(GRID @ self.b_marginal)

    @property
    def v_mean(self) -> float:
        return float(GRID @ self.v_marginal)


def hand_class(cat: int) -> int:
    return 0 if cat < PAIR else 1 if cat == PAIR else 2  # FLUSH and above


assert FLUSH > PAIR


def history_counts(history: list[PastHand]) -> np.ndarray:
    """counts[bucket, 0] = bets, counts[bucket, 1] = checks, over both rounds."""
    counts = np.zeros((3, 2), dtype=int)
    for h in history:
        for k, a in zip(h.buckets, h.opponent_actions):
            counts[k, 0 if a == BET else 1] += 1
    return counts


@lru_cache(maxsize=4096)
def hand_groups(test: TestHand) -> tuple[HandGroup, ...]:
    t = get_tables()
    known = {*test.own, test.shared}
    mine = t["scores"][test.own[0], test.own[1], test.shared]
    groups: Counter = Counter()
    for x, y in combinations([c for c in range(52) if c not in known], 2):
        k1 = bucket(t["round1"][x, y])
        k2 = bucket(t["round2"][x, y, test.shared])
        theirs = t["scores"][x, y, test.shared]
        outcome = WIN if mine > theirs else TIE if mine == theirs else LOSE
        groups[(k1, k2, hand_class(int(t["categories"][x, y, test.shared])), outcome)] += 1
    return tuple(HandGroup(*key, n) for key, n in sorted(groups.items()))


def _bet_probs(B: np.ndarray, V: np.ndarray) -> np.ndarray:
    """(3, ...) array of P(bet | bucket) for weak, medium, strong."""
    return np.stack([B, (B + V) / 2, V])


def theta_log_prior(prior: Prior) -> np.ndarray:
    B, V = np.meshgrid(GRID, GRID, indexing="ij")
    return beta_dist.logpdf(B, *prior.b) + beta_dist.logpdf(V, *prior.v)


def history_log_lik(counts: np.ndarray) -> np.ndarray:
    """Log-likelihood on the (b, v) grid; counts may be fractional (weighted)."""
    B, V = np.meshgrid(GRID, GRID, indexing="ij")
    p = _bet_probs(B, V)
    return sum(counts[k, 0] * np.log(p[k]) + counts[k, 1] * np.log(1 - p[k]) for k in range(3))


def infer(history: list[PastHand], test: TestHand | None, prior: Prior = Prior()) -> Posterior:
    log_theta = theta_log_prior(prior) + history_log_lik(history_counts(history))
    return infer_from_log_theta(log_theta, test)


def infer_from_log_theta(log_theta: np.ndarray, test: TestHand | None) -> Posterior:
    """Posterior given unnormalized log P(b, v | history) on the grid."""
    if test is None:
        w = np.exp(log_theta - log_theta.max())
        w /= w.sum()
        return Posterior(w.sum(1), w.sum(0), np.full(3, np.nan), np.full(3, np.nan), w)

    groups = hand_groups(test)
    B, V = np.meshgrid(GRID, GRID, indexing="ij")
    p = _bet_probs(B, V)
    log_joint = np.empty((len(GRID), len(GRID), len(groups)))
    for g_i, g in enumerate(groups):
        lik = np.zeros_like(B)
        for k, a in zip((g.k1, g.k2), test.opponent_actions):
            lik += np.log(p[k] if a == BET else 1 - p[k])
        log_joint[:, :, g_i] = log_theta + lik + np.log(g.count)
    w = np.exp(log_joint - log_joint.max())
    w /= w.sum()

    theta = w.sum(2)
    per_group = w.sum((0, 1))
    hand_cls, outcome = np.zeros(3), np.zeros(3)
    for g_i, g in enumerate(groups):
        hand_cls[g.hand_class] += per_group[g_i]
        outcome[g.outcome] += per_group[g_i]
    return Posterior(theta.sum(1), theta.sum(0), hand_cls, outcome, theta, groups, per_group)


def action_values(test: TestHand, post: Posterior, my_paid: int, opp_paid: int) -> dict[str, float]:
    """Expected net chips of each available round-2 action under a posterior.

    Facing a bet: call (showdown for opp_paid each) or fold (lose my_paid).
    After a check: check (showdown for my_paid each) or bet 4, where the
    opponent folds a weak hand (we win opp_paid) and calls otherwise (showdown
    for my_paid + 4 each). Ties pay nothing.
    """
    sign = {WIN: 1.0, TIE: 0.0, LOSE: -1.0}
    edge = sum(pr * sign[g.outcome] for g, pr in zip(post.groups, post.group_probs))  # P(win) - P(lose)
    if test.opponent_actions[1] == BET:
        return {"call": opp_paid * edge, "fold": -float(my_paid)}
    bet = sum(pr * (opp_paid if g.k2 == WEAK else (my_paid + 4) * sign[g.outcome])
              for g, pr in zip(post.groups, post.group_probs))
    return {"check": my_paid * edge, "bet": float(bet)}


def call_value(test: TestHand, outcome: np.ndarray) -> float:
    """EV(call) - EV(fold) when facing the opponent's round-2 bet.

    The observer has matched round 1 (called a bet or checked back), so before
    the decision they have paid 1 (+2 if the opponent bet in round 1) and the
    opponent has paid 4 more.
    """
    paid = 1 + (2 if test.opponent_actions[0] == BET else 0)
    final = paid + 4
    ev_call = final * (outcome[WIN] - outcome[LOSE])
    ev_fold = -paid
    return ev_call - ev_fold


def p_call(test: TestHand, outcome: np.ndarray, beta: float = 1.0) -> float:
    return float(1 / (1 + np.exp(-beta * call_value(test, outcome))))
