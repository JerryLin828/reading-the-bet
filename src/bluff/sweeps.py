"""Robustness sweeps: do the main predictions survive other reasonable settings?

The main summary is the A/B gap: P(observer loses | opponent A bets twice) -
P(observer loses | opponent B bets twice), where A and B bet equally often but
A's shown bets were strong hands and B's were weak. A learner that uses the
shown cards should have a large positive gap; one that ignores them, ~0.

Sweeps (each changes one setting and keeps the rest at baseline):
  S1 strength-bucket cutoffs            S4 test-hand strength range
  S2 prior mean and concentration       S5 opponent style grid (learning error)
  S3 how extreme opponent B is          S6 style-grid resolution (numerical check)
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from . import inference, opponent
from .inference import LOSE, Prior
from .models import CardBlind, FixedStyle, Forgetting, FullBayes, bucket_shares
from .opponent import Style, simulate_history
from .stimuli import bluffer_history, controlled_history, sample_test_hands

BASE_EDGES = (1 / 3, 2 / 3)
BASE_PRIOR = Prior()
BASE_TEST_RANGE = (0.4, 0.75)


def models_for(prior: Prior):
    return [FullBayes(prior), FixedStyle(prior), CardBlind(prior), Forgetting(prior=prior)]


def beta_from_mean(mean: float, concentration: float) -> tuple[float, float]:
    return (mean * concentration, (1 - mean) * concentration)


@contextmanager
def bucket_edges(edges: tuple[float, float]):
    """Temporarily change the weak/strong cutoffs; clears caches that depend on them."""
    old = opponent.BUCKET_EDGES
    opponent.BUCKET_EDGES = edges
    inference.hand_groups.cache_clear()
    bucket_shares.cache_clear()
    try:
        yield
    finally:
        opponent.BUCKET_EDGES = old
        inference.hand_groups.cache_clear()
        bucket_shares.cache_clear()


@contextmanager
def grid_resolution(n: int):
    old = inference.GRID
    step = 1 / n
    inference.GRID = np.round(np.arange(step / 2, 1.0, step), 6)
    try:
        yield
    finally:
        inference.GRID = old


@dataclass
class SweepConfig:
    seed: int = 0
    n_test_hands: int = 12
    n_stimulus_seeds: int = 10
    lengths: tuple[int, ...] = (4, 12)
    b_lengths: tuple[int, ...] = (8, 16)  # S3 needs n/2 bets to split evenly into quarters
    e2_sessions: int = 20
    e2_hands: int = 30

    @classmethod
    def quick(cls) -> "SweepConfig":
        return cls(n_test_hands=3, n_stimulus_seeds=2, lengths=(4,), b_lengths=(8,), e2_sessions=2, e2_hands=6)


def _ab_rows(cfg: SweepConfig, sweep: str, setting: str, prior: Prior, lengths, make_b,
             test_range=BASE_TEST_RANGE, tag: int = 0) -> list[dict]:
    """A/B gap per model, one row per (length, stimulus seed)."""
    tests = sample_test_hands(np.random.default_rng([cfg.seed, 0]), cfg.n_test_hands, test_range)
    rows = []
    for n in lengths:
        for s in range(cfg.n_stimulus_seeds):
            rng = np.random.default_rng([cfg.seed, 50, tag, n, s])
            hist_a = controlled_history(rng, n, n // 2, True)
            hist_b = make_b(rng, n)
            for m in models_for(prior):
                pa = np.mean([m.predict(hist_a, t).outcome[LOSE] for t in tests])
                pb = np.mean([m.predict(hist_b, t).outcome[LOSE] for t in tests])
                ba = np.mean([m.predict(hist_a, t).bluff for t in tests])
                bb = np.mean([m.predict(hist_b, t).bluff for t in tests])
                rows.append({"sweep": sweep, "setting": setting, "n_hands": n, "stimulus_seed": s,
                             "model": m.name, "p_lose_A": float(pa), "p_lose_B": float(pb),
                             "gap": float(pa - pb), "bluff_gap": float(bb - ba)})
    return rows


def _extreme_b(rng, n):
    return controlled_history(rng, n, n // 2, False)


def s1_cutoffs(cfg: SweepConfig) -> list[dict]:
    rows = []
    for i, edges in enumerate([(0.25, 0.75), (0.3, 0.7), BASE_EDGES, (0.4, 0.6)]):
        label = f"{edges[0]:.2f} / {edges[1]:.2f}" + (" (baseline)" if edges == BASE_EDGES else "")
        with bucket_edges(edges):
            rows += _ab_rows(cfg, "S1 cutoffs", label, BASE_PRIOR, cfg.lengths, _extreme_b, tag=10 + i)
    return rows


PRIOR_SETTINGS = {
    "uniform Beta(1,1)": Prior(b=(1.0, 1.0), v=(1.0, 1.0)),
    "weak (concentration 3.5)": Prior(b=beta_from_mean(2 / 7, 3.5), v=beta_from_mean(5 / 7, 3.5)),
    "baseline (concentration 7)": BASE_PRIOR,
    "strong (concentration 14)": Prior(b=beta_from_mean(2 / 7, 14), v=beta_from_mean(5 / 7, 14)),
    "very strong (concentration 35)": Prior(b=beta_from_mean(2 / 7, 35), v=beta_from_mean(5 / 7, 35)),
    "bluff-heavy mean (b 0.5)": Prior(b=beta_from_mean(0.5, 7), v=beta_from_mean(5 / 7, 7)),
}


def s2_priors(cfg: SweepConfig) -> list[dict]:
    rows = []
    for i, (label, prior) in enumerate(PRIOR_SETTINGS.items()):
        rows += _ab_rows(cfg, "S2 prior", label, prior, cfg.lengths, _extreme_b, tag=20 + i)
    return rows


def s3_b_realism(cfg: SweepConfig) -> list[dict]:
    rows = []
    settings = [("extreme: bets weak, checks strong (baseline)", _extreme_b)]
    for q in (1.0, 0.75, 0.5, 0.25):
        settings.append((f"{int(q * 100)}% of bets are bluffs, checks weak",
                         lambda rng, n, q=q: bluffer_history(rng, n, n // 2, q)))
    for i, (label, fn) in enumerate(settings):
        rows += _ab_rows(cfg, "S3 opponent B", label, BASE_PRIOR, cfg.b_lengths, fn, tag=30 + i)
    return rows


def s4_test_range(cfg: SweepConfig) -> list[dict]:
    rows = []
    for i, rng_ in enumerate([(0.3, 0.5), (0.45, 0.65), BASE_TEST_RANGE, (0.6, 0.8)]):
        label = f"{rng_[0]:.2f}-{rng_[1]:.2f}" + (" (baseline)" if rng_ == BASE_TEST_RANGE else "")
        rows += _ab_rows(cfg, "S4 test hands", label, BASE_PRIOR, cfg.lengths, _extreme_b, rng_, tag=40 + i)
    return rows


def s5_style_grid(cfg: SweepConfig) -> list[dict]:
    """Absolute error of each model's bluff estimate after e2_hands random hands."""
    rows = []
    for b in (0.1, 0.3, 0.5, 0.7):
        for v in (0.5, 0.7, 0.9):
            for session in range(cfg.e2_sessions):
                rng = np.random.default_rng([cfg.seed, 55, int(b * 10), int(v * 10), session])
                hist = simulate_history(Style(b, v), cfg.e2_hands, rng)
                for m in models_for(BASE_PRIOR):
                    b_est, _ = m.style_estimate(hist)
                    rows.append({"sweep": "S5 style grid", "true_b": b, "true_v": v, "session": session,
                                 "model": m.name, "b_estimate": b_est, "abs_error": abs(b_est - b)})
    return rows


def s6_grid_resolution(cfg: SweepConfig) -> list[dict]:
    rows = []
    for i, n in enumerate((20, 40)):
        with grid_resolution(n):
            rows += _ab_rows(cfg, "S6 grid", f"{n} x {n}" + (" (baseline)" if n == 20 else ""),
                             BASE_PRIOR, cfg.lengths[-1:], _extreme_b, tag=60)
    return rows


ALL_SWEEPS = {"s1": s1_cutoffs, "s2": s2_priors, "s3": s3_b_realism, "s4": s4_test_range,
              "s5": s5_style_grid, "s6": s6_grid_resolution}
