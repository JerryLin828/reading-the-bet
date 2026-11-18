"""Candidate models of how an observer reads an opponent.

Every model answers the same questions about a test hand, so all of them can
be compared against the same human responses:
  - P(opponent holds high card / pair / flush or better)
  - P(observer wins / ties / loses)
  - estimated bluffing tendency b
  - EV(call) - EV(fold), and P(call) through a softmax

Models:
  FullBayes   learns (b, v) from every past bet and the cards shown with it.
  FixedStyle  ignores the history and assumes the population-average style.
  CardBlind   the frequency heuristic: learns from how often the opponent bets
              but ignores which cards were shown, so it treats every past
              decision as coming from a hand of unknown strength.
  Forgetting  FullBayes with older hands down-weighted by lam per hand of age.
              The most recent hand always has weight 1, so lam = 1 is FullBayes
              and lam = 0 remembers only the last hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import inference as _inf
from .game import BET
from .inference import (
    LOSE, Prior, TestHand, WIN, _bet_probs, call_value, hand_groups, history_counts,
    history_log_lik, infer_from_log_theta, theta_log_prior,
)
from .opponent import PastHand, Style, bucket
from .strength import PAIRS, get_tables

@lru_cache(maxsize=None)
def bucket_shares() -> tuple[np.ndarray, np.ndarray]:
    """Share of hands in each strength bucket (weak, medium, strong) in round 1
    and round 2. CardBlind uses these to average over the unknown strength
    behind each past decision."""
    t = get_tables()
    a, b = PAIRS[:, 0], PAIRS[:, 1]
    r1 = t["round1"][a, b]
    r2 = t["round2"][a[:, None], b[:, None], np.arange(52)[None, :]]
    r2 = r2[~np.isnan(r2)]
    return tuple(np.bincount([bucket(x) for x in r], minlength=3) / len(r) for r in (r1, r2))


@dataclass(frozen=True)
class Prediction:
    hand_class: np.ndarray  # P(high card, pair, flush or better)
    outcome: np.ndarray     # P(observer wins, ties, loses)
    bluff: float            # estimated b
    call_value: float       # EV(call) - EV(fold); nan if the opponent checked round 2

    def p_call(self, beta: float = 1.0) -> float:
        return float(1 / (1 + np.exp(-beta * self.call_value)))


def _prediction(test: TestHand, hand_class, outcome, bluff) -> Prediction:
    cv = call_value(test, outcome) if test.opponent_actions[1] == BET else float("nan")
    return Prediction(np.asarray(hand_class), np.asarray(outcome), float(bluff), cv)


class _GridModel:
    """A learner defined by its unnormalized log P(b, v | history) on the grid."""

    def log_theta(self, history: list[PastHand]) -> np.ndarray:
        raise NotImplementedError

    def predict(self, history: list[PastHand], test: TestHand) -> Prediction:
        post = infer_from_log_theta(self.log_theta(history), test)
        return _prediction(test, post.hand_class, post.outcome, post.b_mean)

    def style_estimate(self, history: list[PastHand]) -> tuple[float, float]:
        """Posterior means of (b, v) from the history alone."""
        post = infer_from_log_theta(self.log_theta(history), None)
        return post.b_mean, post.v_mean


@dataclass(frozen=True)
class FullBayes(_GridModel):
    prior: Prior = Prior()
    name: str = "full Bayesian"

    def log_theta(self, history: list[PastHand]) -> np.ndarray:
        return theta_log_prior(self.prior) + history_log_lik(history_counts(history))


@dataclass(frozen=True)
class FixedStyle:
    prior: Prior = Prior()
    name: str = "fixed style"

    @property
    def style(self) -> Style:
        (ab, bb), (av, bv) = self.prior.b, self.prior.v
        return Style(ab / (ab + bb), av / (av + bv))

    def predict(self, history: list[PastHand], test: TestHand) -> Prediction:
        p = [self.style.bet_prob(k) for k in range(3)]
        groups = hand_groups(test)
        w = np.array([
            g.count
            * (p[g.k1] if test.opponent_actions[0] == BET else 1 - p[g.k1])
            * (p[g.k2] if test.opponent_actions[1] == BET else 1 - p[g.k2])
            for g in groups
        ])
        w /= w.sum()
        hand_cls, outcome = np.zeros(3), np.zeros(3)
        for wi, g in zip(w, groups):
            hand_cls[g.hand_class] += wi
            outcome[g.outcome] += wi
        return _prediction(test, hand_cls, outcome, self.style.b)

    def style_estimate(self, history: list[PastHand]) -> tuple[float, float]:
        return self.style.b, self.style.v


@dataclass(frozen=True)
class CardBlind(_GridModel):
    prior: Prior = Prior()
    name: str = "frequency heuristic"

    def log_theta(self, history: list[PastHand]) -> np.ndarray:
        B, V = np.meshgrid(_inf.GRID, _inf.GRID, indexing="ij")  # read at call time (sweepable)
        p = _bet_probs(B, V)
        log_lik = np.zeros_like(B)
        for h in history:
            for rnd, a in enumerate(h.opponent_actions):
                q = np.tensordot(bucket_shares()[rnd], p, axes=1)  # P(bet) with strength unknown
                log_lik += np.log(q if a == BET else 1 - q)
        return theta_log_prior(self.prior) + log_lik


@dataclass(frozen=True)
class Forgetting(_GridModel):
    lam: float = 0.8
    prior: Prior = Prior()
    name: str = "forgetting"

    def log_theta(self, history: list[PastHand]) -> np.ndarray:
        counts = np.zeros((3, 2))
        for age, h in enumerate(reversed(history)):  # age 0 = most recent hand
            counts += self.lam ** age * history_counts([h])
        return theta_log_prior(self.prior) + history_log_lik(counts)


ALL_MODELS = (FullBayes(), FixedStyle(), CardBlind(), Forgetting())

__all__ = ["Prediction", "FullBayes", "FixedStyle", "CardBlind", "Forgetting", "ALL_MODELS", "WIN", "LOSE"]
