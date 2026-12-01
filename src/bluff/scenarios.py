"""Build experiment scenarios (stimuli) with every model's predictions attached.

Each scenario shows one opponent: optionally a cover story, a history of shown
hands against another player, then a test hand against the participant. The
opponent bets in round 1, then either bets again (the participant calls or
folds) or checks (the participant checks or bets).

12 scored hands per version:
  Part 1 (4): no history; cover story "none" or "bluffs a lot", each with one
    bet-bet hand and one bet-check hand.
  Part 2 (8): opponent A, B or C (see stimuli.OPPONENTS) x history of 4 or 12
    hands, plus a second 12-hand trial for B and C. Every opponent bets in half
    of its shown hands, so betting frequency never distinguishes them.
Within a version each opponent gets both a bet-bet and a bet-check hand (B and
C after 12 shown hands as well), and the participant holds four high-card hands
and four pairs. The two versions swap these assignments, so across participants
every combination appears.

For each Part 2 hand several random histories are tried and the one where the
models disagree most is kept, so each trial is as informative as possible.

Every scenario also stores a hidden `answer`: an opponent hand sampled from a
"true" style consistent with the history, for scoring and the end summary. It
must never be shown before the participant responds.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .cards import card_to_str
from .evaluator import describe, score
from .game import BET, CALL, CHECK, Deal, State
from .inference import LOSE, Prior, TestHand, action_values, infer_from_log_theta
from .models import ALL_MODELS, CardBlind, FixedStyle, Forgetting, FullBayes
from .opponent import MEDIUM, PastHand, Style, bucket
from .stimuli import opponent_history, sample_test_hand
from .strength import get_tables

DEFAULT_PRIOR = Prior()
BLUFFER_PRIOR = Prior(b=(5.0, 2.0))
COVER_STORIES = {
    "none": (None, DEFAULT_PRIOR),
    "bluffs a lot": ("Regulars at this table say this player bluffs a lot.", BLUFFER_PRIOR),
}
# "True" styles used only to sample the hidden answer for each test hand.
TRUE_STYLE = {
    "bets were strong": Style(0.15, 0.85),
    "bets were weak": Style(0.85, 0.15),
    "bets were mixed": Style(0.5, 0.9),  # C: bets every strong hand, bluffs some weak ones
    "none": Style(2 / 7, 5 / 7),
    "bluffs a lot": Style(0.7, 0.7),
}
# Part 2 opponents (see stimuli.OPPONENTS): A honest, B bluffs and slow-plays, C realistic bluffer.
SHOWN = {"A": "bets were strong", "B": "bets were weak", "C": "bets were mixed"}
OPPONENT_NAMES = ["Fox", "Owl", "Otter", "Heron", "Badger", "Lynx", "Raven", "Hare", "Wolf", "Crane",
                  "Marten", "Stoat", "Bison", "Gecko", "Ibis", "Koala"]


BET_BET, BET_CHECK = (BET, BET), (BET, CHECK)
EXTRA_LONG = ("B", "C")  # opponents that get a second 12-hand trial


@dataclass(frozen=True)
class StimulusConfig:
    seed: int = 0
    n_versions: int = 2
    part2_lengths: tuple[int, ...] = (4, 12)  # even, so every opponent bets in exactly half its hands
    candidates_per_condition: int = 20


def _models(prior: Prior):
    return [FullBayes(prior), FixedStyle(prior), CardBlind(prior), Forgetting(prior=prior)]


def _hand_dict(h: PastHand) -> dict:
    s_opp = score(*h.opponent_cards, h.shared)
    s_oth = score(*h.other_cards, h.shared)
    return {
        "opponent_cards": [card_to_str(c) for c in h.opponent_cards],
        "other_cards": [card_to_str(c) for c in h.other_cards],
        "shared": card_to_str(h.shared),
        "opponent_actions": list(h.opponent_actions),
        "opponent_hand": describe(*h.opponent_cards, h.shared),
        # Share of possible hands the opponent's final hand beats; shown to participants
        # so that e.g. "ace high" with a shared ace reads as weak (see FINDINGS decision log).
        "opponent_strength": round(float(get_tables()["round2"][h.opponent_cards[0], h.opponent_cards[1], h.shared]), 3),
        "other_hand": describe(*h.other_cards, h.shared),
        "winner": "opponent" if s_opp > s_oth else "other" if s_oth > s_opp else "tie",
    }


def _sample_answer(test: TestHand, style: Style, rng: np.random.Generator) -> tuple[int, int]:
    """An opponent hand drawn from P(hand | the test-hand actions, style)."""
    t = get_tables()
    known = {*test.own, test.shared}
    hands, weights = [], []
    for x, y in combinations([c for c in range(52) if c not in known], 2):
        w = 1.0
        for k, a in zip((bucket(t["round1"][x, y]), bucket(t["round2"][x, y, test.shared])),
                        test.opponent_actions):
            p = style.bet_prob(k)
            w *= p if a == BET else 1 - p
        hands.append((x, y))
        weights.append(w)
    weights = np.array(weights) / sum(weights)
    return hands[rng.choice(len(hands), p=weights)]


def _spread(history: list[PastHand], test: TestHand, prior: Prior) -> float:
    p_lose = [m.predict(history, test).outcome[LOSE] for m in _models(prior)]
    return max(p_lose) - min(p_lose)


def build_scenario(sid: str, part: int, condition: dict, history: list[PastHand], test: TestHand,
                   prior: Prior, cover_text: str | None, true_style: Style, name: str,
                   rng: np.random.Generator) -> dict:
    t = get_tables()
    opp = _sample_answer(test, true_style, rng)
    state = State(Deal((opp, test.own), test.shared))
    for a in (test.opponent_actions[0], CALL if test.opponent_actions[0] == BET else CHECK,
              test.opponent_actions[1]):
        state = state.apply(a)
    paid_opp, paid_me = state.contributions()
    mine, theirs = score(*test.own, test.shared), score(*opp, test.shared)
    opp_strength = float(t["round2"][opp[0], opp[1], test.shared])

    predictions = {}
    for m in _models(prior):
        p = m.predict(history, test)
        predictions[m.name] = {
            "hand_class": [round(float(x), 4) for x in p.hand_class],
            "outcome": [round(float(x), 4) for x in p.outcome],
            "bluff": round(p.bluff, 4),
            "call_value": round(float(p.call_value), 4),
        }
    p_lose = [v["outcome"][LOSE] for v in predictions.values()]

    # Benchmarks for the end-of-study summary. The ideal reader is the full
    # Bayesian model: it picks the action with the highest expected chips.
    # Hindsight is the best action knowing the opponent's actual cards.
    post = infer_from_log_theta(FullBayes(prior).log_theta(history), test)
    values = action_values(test, post, paid_me, paid_opp)
    ideal_choice = max(values, key=values.get)
    outcome = "win" if mine > theirs else "lose" if theirs > mine else "tie"
    showdown = lambda stake: {"win": stake, "lose": -stake, "tie": 0}[outcome]  # noqa: E731
    calls = bool(bucket(opp_strength) >= MEDIUM)
    actual = ({"call": showdown(paid_opp), "fold": -paid_me} if test.opponent_actions[1] == BET
              else {"check": showdown(paid_me), "bet": showdown(paid_me + 4) if calls else paid_opp})
    benchmarks = {
        "ideal_expected": {a: round(v, 3) for a, v in values.items()},
        "ideal_choice": ideal_choice,
        "ideal_chips": actual[ideal_choice],  # what the ideal choice actually won on this deal
        "hindsight_choice": max(actual, key=actual.get),
        "hindsight_chips": max(actual.values()),
    }
    return {
        "id": sid,
        "part": part,
        "condition": condition,
        "opponent_name": name,
        "cover_story": cover_text,
        "history": [_hand_dict(h) for h in history],
        "test": {
            "own_cards": [card_to_str(c) for c in test.own],
            "shared": card_to_str(test.shared),
            "own_hand": describe(*test.own, test.shared),
            "own_strength": round(float(t["round2"][test.own[0], test.own[1], test.shared]), 3),
            "opponent_actions": list(test.opponent_actions),
            # facing a bet: call or fold; after a check: check or bet
            "decision": "call_fold" if test.opponent_actions[1] == BET else "check_bet",
            "my_paid": paid_me,
            "opp_paid": paid_opp,
            "pot": paid_opp + paid_me,
            "to_call": paid_opp - paid_me,
        },
        "answer": {  # hidden until after the response
            "opponent_cards": [card_to_str(c) for c in opp],
            "opponent_hand": describe(*opp, test.shared),
            "observer_outcome": "win" if mine > theirs else "lose" if theirs > mine else "tie",
            "opponent_strength": round(opp_strength, 3),
            # If the participant bets after a check, the simulated opponent calls
            # with a medium or strong hand and folds a weak one.
            "opponent_calls_bet": bool(bucket(opp_strength) >= MEDIUM),
            "true_style": {"b": true_style.b, "v": true_style.v},
        },
        "predictions": predictions,
        "benchmarks": benchmarks,
        "model_spread_p_lose": round(max(p_lose) - min(p_lose), 4),
    }


def comprehension_items(rng: np.random.Generator, n: int = 4) -> list[dict]:
    """'Which hand wins?' questions, each pairing hands of different types."""
    items = []
    while len(items) < n:
        cards = rng.choice(52, 6, replace=False)
        a, b = tuple(cards[:3]), tuple(cards[3:])
        da, db = describe(*a), describe(*b)
        sa, sb = score(*a), score(*b)
        if da.split()[-1] == db.split()[-1] or sa == sb:  # skip near-identical or tied pairs
            continue
        items.append({"hand_a": [card_to_str(c) for c in a], "hand_b": [card_to_str(c) for c in b],
                      "hand_a_name": da, "hand_b_name": db, "answer": "a" if sa > sb else "b"})
    return items


def build_version(cfg: StimulusConfig, version: int) -> dict:
    rng = np.random.default_rng([cfg.seed, 8, version])
    names = list(rng.permutation(OPPONENT_NAMES))
    scenarios = []
    i = 0

    # Part 1: one bet-bet hand (high card) and one bet-check hand per cover story;
    # the bet-check hands are a big hand or a pair, swapped between versions.
    second_kinds = ["big", "pair"] if version % 2 == 0 else ["pair", "big"]
    for (story, (text, prior)), second in zip(COVER_STORIES.items(), second_kinds):
        for actions, kind in ((BET_BET, "high"), (BET_CHECK, second)):
            test = sample_test_hand(rng, kind, actions)
            scenarios.append(build_scenario(
                f"v{version}-p1-{i:02d}", 1,
                {"cover_story": story, "test_actions": "-".join(actions), "hand_kind": kind},
                [], test, prior, text, TRUE_STYLE[story], names[i % len(names)], rng))
            i += 1

    # Part 2: one hand per opponent x history length. Actions alternate so each
    # opponent gets one bet-bet and one bet-check hand; hand kind follows length.
    for li, n in enumerate(cfg.part2_lengths):
        for ki, (kind, shown) in enumerate(SHOWN.items()):
            actions = BET_BET if (li + ki + version) % 2 == 0 else BET_CHECK
            hand_kind = "high" if (li + version) % 2 == 0 else "pair"
            test = sample_test_hand(rng, hand_kind, actions)
            candidates = [opponent_history(rng, kind, n, n // 2) for _ in range(cfg.candidates_per_condition)]
            history = max(candidates, key=lambda h: _spread(h, test, DEFAULT_PRIOR))
            scenarios.append(build_scenario(
                f"v{version}-p2-{i:02d}", 2,
                {"n_hands": n, "opponent": kind, "shown_hands": shown,
                 "test_actions": "-".join(actions), "hand_kind": hand_kind},
                history, test, DEFAULT_PRIOR, None, TRUE_STYLE[shown], names[i % len(names)], rng))
            i += 1

    # Two extra hands for the most informative cells: B and C with the longest
    # history, each with the other opponent action, so within a version B and C
    # get both a bet-bet and a bet-check hand after 12 shown hands. Hand kinds
    # differ between them, giving 4 high-card hands and 4 pairs in Part 2.
    li, n = len(cfg.part2_lengths) - 1, cfg.part2_lengths[-1]
    for ki, (kind, shown) in enumerate(SHOWN.items()):
        if kind not in EXTRA_LONG:
            continue
        actions = BET_CHECK if (li + ki + version) % 2 == 0 else BET_BET
        hand_kind = "high" if (ki + version) % 2 == 0 else "pair"
        test = sample_test_hand(rng, hand_kind, actions)
        candidates = [opponent_history(rng, kind, n, n // 2) for _ in range(cfg.candidates_per_condition)]
        history = max(candidates, key=lambda h: _spread(h, test, DEFAULT_PRIOR))
        scenarios.append(build_scenario(
            f"v{version}-p2-{i:02d}", 2,
            {"n_hands": n, "opponent": kind, "shown_hands": shown,
             "test_actions": "-".join(actions), "hand_kind": hand_kind},
            history, test, DEFAULT_PRIOR, None, TRUE_STYLE[shown], names[i % len(names)], rng))
        i += 1

    return {
        "version": version,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
        "comprehension": comprehension_items(rng),
        "scenarios": scenarios,
    }
