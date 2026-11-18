import numpy as np

from bluff.experiments import Config, e1_explaining_away, e2_learning, e3_prior, e4_conditions
from bluff.game import BET
from bluff.opponent import STRONG, WEAK
from bluff.stimuli import controlled_history

CFG = Config.quick()


def test_controlled_history_composition():
    hist = controlled_history(np.random.default_rng(0), 12, 4, bets_strong=False)
    bets = [h for h in hist if h.opponent_actions == (BET, BET)]
    assert len(hist) == 12 and len(bets) == 4
    assert all(h.buckets == (WEAK, WEAK) for h in bets)
    assert all(h.buckets == (STRONG, STRONG) for h in hist if h not in bets)


def test_experiments_are_reproducible():
    for fn in (e1_explaining_away, e2_learning, e3_prior, e4_conditions):
        assert fn(CFG) == fn(CFG)


def test_e1_full_bayes_separates_a_and_b():
    rows = [r for r in e1_explaining_away(CFG) if r["model"] == "full Bayesian" and r["n_hands"] == 8]
    a = np.mean([r["p_lose"] for r in rows if r["history"].startswith("A")])
    b = np.mean([r["p_lose"] for r in rows if r["history"].startswith("B")])
    assert a > b + 0.2
