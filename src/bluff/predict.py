"""Model predictions for the experiment's scenarios, with adjustable parameters.

For each scenario (rebuilt from stimuli/version_<k>.json) a model gives:
  p_win  P(observer wins), ties counted as half -- compared with the 1-10
         "how likely is it that you will win" rating
  bluff  the estimated bluffing tendency b -- compared with the bluff rating
  dev    EV(aggressive) - EV(passive): call minus fold after a bet, bet minus
         check after a check -- drives the choice model

Models and their free parameter:
  full        full Bayesian; kappa = prior concentration (baseline 7)
  forgetting  full Bayesian with older hands down-weighted; lam (baseline 0.8)
  heuristic   frequency heuristic (ignores shown cards); kappa
  fixed       fixed population style, ignores history
All priors keep the study's means: b 2/7 and v 5/7, or b 5/7 for the
"bluffs a lot" cover story.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .cards import card_from_str
from .game import BET
from .inference import (
    LOSE, TIE, WIN, Posterior, Prior, TestHand, action_values, hand_groups, infer_from_log_theta,
)
from .models import CardBlind, FixedStyle, Forgetting, FullBayes
from .opponent import PastHand, Style

STIMULI = Path(__file__).resolve().parents[2] / "stimuli"
MODEL_NAMES = ("full", "forgetting", "heuristic", "fixed")


@dataclass(frozen=True)
class Scenario:
    id: str
    history: tuple[PastHand, ...]
    test: TestHand
    bluffer_story: bool
    my_paid: int
    opp_paid: int


def _cards(strs):
    return tuple(card_from_str(s) for s in strs)


@lru_cache(maxsize=None)
def load_scenarios(version: int) -> dict[str, Scenario]:
    data = json.loads((STIMULI / f"version_{version}.json").read_text())
    out = {}
    for s in data["scenarios"]:
        hist = tuple(PastHand(_cards(h["opponent_cards"]), _cards(h["other_cards"]),
                              card_from_str(h["shared"]), tuple(h["opponent_actions"])) for h in s["history"])
        t = s["test"]
        test = TestHand(_cards(t["own_cards"]), card_from_str(t["shared"]), tuple(t["opponent_actions"]))
        out[s["id"]] = Scenario(s["id"], hist, test, s["condition"].get("cover_story") == "bluffs a lot",
                                t["my_paid"], t["opp_paid"])
    return out


def prior(kappa: float, bluffer_story: bool) -> Prior:
    b_mean = 5 / 7 if bluffer_story else 2 / 7
    v_mean = 5 / 7
    return Prior(b=(b_mean * kappa, (1 - b_mean) * kappa), v=(v_mean * kappa, (1 - v_mean) * kappa))


def _fixed_posterior(style: Style, test: TestHand) -> Posterior:
    groups = hand_groups(test)
    p = [style.bet_prob(k) for k in range(3)]
    w = np.array([g.count * (p[g.k1] if test.opponent_actions[0] == BET else 1 - p[g.k1])
                  * (p[g.k2] if test.opponent_actions[1] == BET else 1 - p[g.k2]) for g in groups])
    w = w / w.sum()
    outcome = np.zeros(3)
    for wi, g in zip(w, groups):
        outcome[g.outcome] += wi
    nan = np.full(3, np.nan)
    return Posterior(nan, nan, nan, outcome, np.full((1, 1), np.nan), groups, w)


@lru_cache(maxsize=None)
def predict(model: str, param: float, version: int, scenario_id: str) -> tuple[float, float, float]:
    """(p_win, bluff estimate, EV(aggressive) - EV(passive)) for one scenario."""
    s = load_scenarios(version)[scenario_id]
    history = list(s.history)
    if model == "fixed":
        pr = prior(7.0, s.bluffer_story)
        style = FixedStyle(pr).style
        post, bluff = _fixed_posterior(style, s.test), style.b
    else:
        if model == "full":
            m = FullBayes(prior(param, s.bluffer_story))
        elif model == "heuristic":
            m = CardBlind(prior(param, s.bluffer_story))
        elif model == "forgetting":
            m = Forgetting(lam=param, prior=prior(7.0, s.bluffer_story))
        else:
            raise ValueError(model)
        post = infer_from_log_theta(m.log_theta(history), s.test)
        bluff = post.b_mean
    values = action_values(s.test, post, s.my_paid, s.opp_paid)
    dev = values["call"] - values["fold"] if "call" in values else values["bet"] - values["check"]
    p_win = float(post.outcome[WIN] + 0.5 * post.outcome[TIE])
    return p_win, float(bluff), float(dev)


DEFAULT_PARAM = {"full": 7.0, "forgetting": 0.8, "heuristic": 7.0, "fixed": 0.0}


def add_predictions(trials, model: str, param: float | None = None, prefix: str | None = None):
    """Add <prefix>_p_win, _bluff, _dev columns to a trials DataFrame."""
    param = DEFAULT_PARAM[model] if param is None else param
    prefix = prefix or model
    preds = [predict(model, float(param), int(v), sid) for v, sid in zip(trials.version, trials.scenario_id)]
    arr = np.array(preds)
    out = trials.copy()
    out[f"{prefix}_p_win"], out[f"{prefix}_bluff"], out[f"{prefix}_dev"] = arr[:, 0], arr[:, 1], arr[:, 2]
    return out


__all__ = ["MODEL_NAMES", "DEFAULT_PARAM", "load_scenarios", "predict", "add_predictions", "prior", "LOSE"]
