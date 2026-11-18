import shutil
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from bluff.cards import cards
from bluff.game import BET, CHECK, deal
from bluff.inference import (
    GRID, LOSE, Prior, TestHand, call_value, hand_class, hand_groups, infer,
)
from bluff.opponent import STRONG, WEAK, PastHand, Style, bucket, play_hand, simulate_history, strength
from bluff.strength import get_tables

TEST = TestHand(own=cards("Kc 9d"), shared=cards("2h")[0], opponent_actions=(BET, BET))


def find_hand(rng, k1, k2) -> PastHand:
    """A random past hand whose opponent cards fall in buckets (k1, k2)."""
    while True:
        d = deal(rng)
        if (bucket(strength(d.private[0], None)), bucket(strength(d.private[0], d.shared))) == (k1, k2):
            return PastHand(d.private[0], d.private[1], d.shared, (CHECK, CHECK))


def with_actions(h: PastHand, actions) -> PastHand:
    return PastHand(h.opponent_cards, h.other_cards, h.shared, actions)


def test_groups_cover_all_opponent_hands():
    groups = hand_groups(TEST)
    assert sum(g.count for g in groups) == 1176


def test_grouped_posterior_matches_per_hand_enumeration():
    # Brute force over every opponent hand on the grid, without grouping.
    t = get_tables()
    history = simulate_history(Style(0.3, 0.8), 5, np.random.default_rng(2))
    post = infer(history, TEST)

    no_test = infer(history, None).joint_theta
    B, V = np.meshgrid(GRID, GRID, indexing="ij")
    p = np.stack([B, (B + V) / 2, V])
    known = {*TEST.own, TEST.shared}
    cls = np.zeros(3)
    for x, y in combinations([c for c in range(52) if c not in known], 2):
        k1, k2 = bucket(t["round1"][x, y]), bucket(t["round2"][x, y, TEST.shared])
        w = (no_test * p[k1] * p[k2]).sum()  # both actions are bets
        cls[hand_class(int(t["categories"][x, y, TEST.shared]))] += w
    assert np.allclose(post.hand_class, cls / cls.sum())


def test_posteriors_normalize():
    post = infer(simulate_history(Style(0.2, 0.7), 8, np.random.default_rng(0)), TEST)
    for dist in (post.b_marginal, post.v_marginal, post.hand_class, post.outcome):
        assert dist.sum() == pytest.approx(1.0)
        assert np.all(dist >= 0)


def test_simulated_betting_rates_match_style():
    rng = np.random.default_rng(5)
    style = Style(0.2, 0.9)
    bets = {WEAK: [], STRONG: []}
    for _ in range(3000):
        h = play_hand(style, deal(rng), rng)
        for k, a in zip(h.buckets, h.opponent_actions):
            if k in bets:
                bets[k].append(a == BET)
    assert np.mean(bets[WEAK]) == pytest.approx(0.2, abs=0.03)
    assert np.mean(bets[STRONG]) == pytest.approx(0.9, abs=0.03)


@pytest.mark.parametrize("style", [Style(0.1, 0.9), Style(0.6, 0.75)])
def test_style_is_recovered_from_many_hands(style):
    post = infer(simulate_history(style, 400, np.random.default_rng(7)), None)
    assert post.b_mean == pytest.approx(style.b, abs=0.06)
    assert post.v_mean == pytest.approx(style.v, abs=0.06)


def test_prior_alone_without_history():
    post = infer([], None, Prior(b=(5, 2)))
    assert post.b_mean > 0.6  # "this player bluffs a lot" cover story


def test_explaining_away():
    """Same betting rate, different shown cards: A bet strong hands, B bet weak ones."""
    rng = np.random.default_rng(11)
    a_hist, b_hist = [], []
    for _ in range(6):
        strong, weak = find_hand(rng, STRONG, STRONG), find_hand(rng, WEAK, WEAK)
        a_hist += [with_actions(strong, (BET, BET)), with_actions(weak, (CHECK, CHECK))]
        b_hist += [with_actions(weak, (BET, BET)), with_actions(strong, (CHECK, CHECK))]
    # Equal betting frequency in both histories.
    assert sum(a.count(BET) for h in a_hist for a in [h.opponent_actions]) == \
           sum(a.count(BET) for h in b_hist for a in [h.opponent_actions])

    post_a, post_b = infer(a_hist, TEST), infer(b_hist, TEST)
    assert post_a.b_mean < post_b.b_mean          # B is judged the bluffer
    assert post_a.outcome[LOSE] > post_b.outcome[LOSE]  # A's bet is more threatening
    assert call_value(TEST, post_a.outcome) < call_value(TEST, post_b.outcome)


webppl_available = shutil.which("npx") and (Path(__file__).parents[1] / "node_modules" / "webppl").exists()


@pytest.mark.skipif(not webppl_available, reason="webppl not installed (run npm install)")
def test_webppl_matches_python():
    from bluff.wppl import infer_webppl

    history = simulate_history(Style(0.4, 0.9), 6, np.random.default_rng(3))
    test = TestHand(cards("Qc Jd"), cards("Qh")[0], (CHECK, BET))
    py, wp = infer(history, test), infer_webppl(history, test)
    for a, b in [(py.b_marginal, wp.b_marginal), (py.v_marginal, wp.v_marginal),
                 (py.hand_class, wp.hand_class), (py.outcome, wp.outcome)]:
        assert np.allclose(a, b, atol=1e-10)
