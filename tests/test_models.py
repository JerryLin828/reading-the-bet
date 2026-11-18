import numpy as np
import pytest

from bluff.cards import cards
from bluff.game import BET, CHECK
from bluff.inference import LOSE, TestHand
from bluff.models import ALL_MODELS, CardBlind, FixedStyle, Forgetting, FullBayes, bucket_shares
from bluff.opponent import STRONG, WEAK, find_past_hand
from test_inference import TEST, ab_histories


def test_bucket_shares_sum_to_one():
    for shares in bucket_shares():
        assert shares.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("model", ALL_MODELS, ids=lambda m: m.name)
def test_predictions_are_distributions(model):
    a_hist, _ = ab_histories(3)
    pred = model.predict(a_hist, TEST)
    for dist in (pred.hand_class, pred.outcome):
        assert dist.sum() == pytest.approx(1.0) and np.all(dist >= 0)
    assert 0 < pred.bluff < 1
    assert 0 < pred.p_call() < 1


def test_only_full_bayes_separates_equal_bet_rates():
    a_hist, b_hist = ab_histories(6)
    full_a, full_b = FullBayes().predict(a_hist, TEST), FullBayes().predict(b_hist, TEST)
    assert full_a.outcome[LOSE] > full_b.outcome[LOSE] + 0.2

    for model in (CardBlind(), FixedStyle()):
        pa, pb = model.predict(a_hist, TEST), model.predict(b_hist, TEST)
        assert np.allclose(pa.outcome, pb.outcome)
        assert pa.bluff == pytest.approx(pb.bluff)


def test_fixed_style_ignores_history():
    a_hist, _ = ab_histories(6)
    assert np.allclose(FixedStyle().predict(a_hist, TEST).outcome, FixedStyle().predict([], TEST).outcome)


def test_card_blind_reads_frequent_betting_as_bluffing():
    rng = np.random.default_rng(4)
    hands = [find_past_hand(rng, WEAK, WEAK, (CHECK, CHECK)) for _ in range(8)]
    rarely = hands
    often = [type(h)(h.opponent_cards, h.other_cards, h.shared, (BET, BET)) for h in hands]
    assert CardBlind().predict(often, TEST).bluff > CardBlind().predict(rarely, TEST).bluff + 0.1


def test_forgetting_limits():
    a_hist, _ = ab_histories(6)
    same_as_full = Forgetting(lam=1.0).predict(a_hist, TEST)
    assert np.allclose(same_as_full.outcome, FullBayes().predict(a_hist, TEST).outcome)
    last_hand_only = Forgetting(lam=0.0).predict(a_hist, TEST)  # 0 ** 0 == 1
    assert np.allclose(last_hand_only.outcome, FullBayes().predict(a_hist[-1:], TEST).outcome)


def test_forgetting_weights_recent_hands_more():
    # The same hands in two orders: bluffs early vs. bluffs late.
    rng = np.random.default_rng(9)
    bluffs = [find_past_hand(rng, WEAK, WEAK, (BET, BET)) for _ in range(4)]
    honest = [find_past_hand(rng, WEAK, WEAK, (CHECK, CHECK)) for _ in range(4)]
    model = Forgetting(lam=0.6)
    assert model.predict(honest + bluffs, TEST).bluff > model.predict(bluffs + honest, TEST).bluff
    full = FullBayes()
    assert full.predict(honest + bluffs, TEST).bluff == pytest.approx(full.predict(bluffs + honest, TEST).bluff)


def test_no_call_value_when_opponent_checks_last():
    test = TestHand(cards("Kc 9d"), cards("2h")[0], (BET, CHECK))
    assert np.isnan(FullBayes().predict([], test).call_value)
