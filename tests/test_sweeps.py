import numpy as np

from bluff import inference, opponent
from bluff.game import BET, CHECK
from bluff.opponent import STRONG, WEAK
from bluff.stimuli import bluffer_history
from bluff.sweeps import SweepConfig, bucket_edges, grid_resolution, s3_b_realism, s6_grid_resolution

CFG = SweepConfig.quick()


def test_bluffer_history_composition():
    hist = bluffer_history(np.random.default_rng(0), 8, 4, 0.75)
    bets = [h for h in hist if h.opponent_actions == (BET, BET)]
    checks = [h for h in hist if h.opponent_actions == (CHECK, CHECK)]
    assert len(bets) == 4 and len(checks) == 4
    assert sum(h.buckets == (WEAK, WEAK) for h in bets) == 3
    assert all(h.buckets == (WEAK, WEAK) for h in checks)
    assert sum(h.buckets == (STRONG, STRONG) for h in bets) == 1


def test_context_managers_restore_settings():
    edges, grid = opponent.BUCKET_EDGES, inference.GRID
    with bucket_edges((0.25, 0.75)):
        assert opponent.BUCKET_EDGES == (0.25, 0.75)
    with grid_resolution(40):
        assert len(inference.GRID) == 40
    assert opponent.BUCKET_EDGES == edges and inference.GRID is grid


def test_heuristics_never_separate_a_and_b():
    for r in s3_b_realism(CFG):
        if r["model"] in ("fixed style", "frequency heuristic"):
            assert abs(r["gap"]) < 1e-9


def test_gap_shrinks_as_b_becomes_less_of_a_bluffer():
    rows = [r for r in s3_b_realism(CFG) if r["model"] == "full Bayesian"]
    gaps = {r["setting"]: r["gap"] for r in rows}
    assert gaps["100% of bets are bluffs, checks weak"] > gaps["25% of bets are bluffs, checks weak"] > 0


def test_grid_resolution_does_not_change_answers():
    rows = s6_grid_resolution(CFG)
    full = [r["gap"] for r in rows if r["model"] == "full Bayesian"]
    assert abs(full[0] - full[1]) < 0.01
