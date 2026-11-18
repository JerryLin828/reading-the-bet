"""Seeded simulation experiments. Each returns a list of row dicts (one CSV each).

E1  Explaining away: opponents A, B and C bet equally often, but A's shown
    bets came with strong hands, B's with weak ones (B also checks its strong
    hands), and C's with a mix (C checks only weak hands). How does each model
    read their next bet, as the history grows?
E2  Learning: simulated opponents of known style; how fast does each model's
    estimate of the bluffing tendency b approach the truth?
E3  Cover-story prior: "this player bluffs a lot" vs. the default prior; how
    long does the prior's effect last as evidence accumulates?
E4  Conditions for the human study: betting frequency x what the shown hands
    were x history length; where do the models disagree most?
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .inference import LOSE, Prior
from .models import ALL_MODELS, FullBayes
from .opponent import Style, simulate_history
from .stimuli import ab_histories, opponent_history, sample_test_hands

# Labels for the three constructed opponents (see stimuli.OPPONENTS).
HISTORY_LABELS = {"A": "A: bets strong hands", "B": "B: bets weak hands", "C": "C: bets strong + some weak"}
SHOWN_LABELS = {"A": "bets were strong", "B": "bets were weak", "C": "bets were mixed"}

STYLES = {"tight": Style(0.1, 0.9), "balanced": Style(0.3, 0.7), "loose": Style(0.6, 0.8)}
BLUFFER_PRIOR = Prior(b=(5.0, 2.0))  # cover story: "this player bluffs a lot"


@dataclass
class Config:
    seed: int = 0
    n_test_hands: int = 12
    n_stimulus_seeds: int = 10      # independent card draws for controlled histories
    e1_lengths: list[int] = field(default_factory=lambda: [2, 4, 6, 8, 12, 16])
    e2_sessions: int = 20
    e2_hands: int = 30
    e3_lengths: list[int] = field(default_factory=lambda: [0, 2, 4, 8, 12, 16])
    e4_lengths: list[int] = field(default_factory=lambda: [3, 12])

    @classmethod
    def quick(cls, seed: int = 0) -> "Config":
        return cls(seed=seed, n_test_hands=3, n_stimulus_seeds=2, e1_lengths=[2, 8],
                   e2_sessions=3, e2_hands=8, e3_lengths=[0, 8], e4_lengths=[3, 12])


def make_test_hands(cfg: Config):
    """The same observer hands are used in every experiment."""
    return sample_test_hands(np.random.default_rng([cfg.seed, 0]), cfg.n_test_hands)


def e1_explaining_away(cfg: Config) -> list[dict]:
    tests = make_test_hands(cfg)
    rows = []
    for stim_seed in range(cfg.n_stimulus_seeds):
        rng = np.random.default_rng([cfg.seed, 1, stim_seed])
        rng_c = np.random.default_rng([cfg.seed, 1, stim_seed, 99])  # own stream: A/B draws unchanged
        for n in cfg.e1_lengths:
            hist_a, hist_b = ab_histories(rng, n)
            hist_c = opponent_history(rng_c, "C", n, n // 2)
            for kind, hist in (("A", hist_a), ("B", hist_b), ("C", hist_c)):
                label = HISTORY_LABELS[kind]
                for model in ALL_MODELS:
                    preds = [model.predict(hist, t) for t in tests]
                    rows.append({
                        "model": model.name, "history": label, "n_hands": n, "stimulus_seed": stim_seed,
                        "p_lose": float(np.mean([p.outcome[LOSE] for p in preds])),
                        "bluff": float(np.mean([p.bluff for p in preds])),
                        "p_call": float(np.mean([p.p_call() for p in preds])),
                    })
    return rows


def e2_learning(cfg: Config) -> list[dict]:
    rows = []
    for style_name, style in STYLES.items():
        for session in range(cfg.e2_sessions):
            rng = np.random.default_rng([cfg.seed, 2, list(STYLES).index(style_name), session])
            history = simulate_history(style, cfg.e2_hands, rng)
            for n in range(cfg.e2_hands + 1):
                for model in ALL_MODELS:
                    b_est, _ = model.style_estimate(history[:n])
                    rows.append({"style": style_name, "true_b": style.b, "session": session,
                                 "n_hands": n, "model": model.name, "b_estimate": b_est})
    return rows


def e3_prior(cfg: Config) -> list[dict]:
    tests = make_test_hands(cfg)
    rows = []
    for stim_seed in range(cfg.n_stimulus_seeds):
        rng = np.random.default_rng([cfg.seed, 3, stim_seed])
        rng_c = np.random.default_rng([cfg.seed, 3, stim_seed, 99])
        for n in cfg.e3_lengths:
            hist_a, hist_b = ab_histories(rng, n)
            hist_c = opponent_history(rng_c, "C", n, n // 2)
            for kind, hist in (("A", hist_a), ("B", hist_b), ("C", hist_c)):
                label = HISTORY_LABELS[kind]
                for prior_name, prior in (("default prior", Prior()), ('told "bluffs a lot"', BLUFFER_PRIOR)):
                    preds = [FullBayes(prior=prior).predict(hist, t) for t in tests]
                    rows.append({
                        "history": label, "prior": prior_name, "n_hands": n, "stimulus_seed": stim_seed,
                        "p_lose": float(np.mean([p.outcome[LOSE] for p in preds])),
                        "bluff": float(np.mean([p.bluff for p in preds])),
                    })
    return rows


def e4_conditions(cfg: Config) -> list[dict]:
    """Average predictions per study condition, plus how much the models disagree."""
    tests = make_test_hands(cfg)
    rows = []
    for n in cfg.e4_lengths:
        for freq_name, frac in (("low", 1 / 3), ("high", 2 / 3)):
            for kind, code in (("A", 1), ("B", 0), ("C", 2)):
                shown_name = SHOWN_LABELS[kind]
                per_model = {m.name: [] for m in ALL_MODELS}
                bluffs = {m.name: [] for m in ALL_MODELS}
                for stim_seed in range(cfg.n_stimulus_seeds):
                    rng = np.random.default_rng([cfg.seed, 4, n, int(frac * 3), code, stim_seed])
                    hist = opponent_history(rng, kind, n, round(frac * n))
                    for m in ALL_MODELS:
                        preds = [m.predict(hist, t) for t in tests]
                        per_model[m.name].append(np.mean([p.outcome[LOSE] for p in preds]))
                        bluffs[m.name].append(np.mean([p.bluff for p in preds]))
                means = {k: float(np.mean(v)) for k, v in per_model.items()}
                row = {"n_hands": n, "bet_frequency": freq_name, "opponent": kind, "shown_hands": shown_name}
                row.update({f"p_lose[{k}]": v for k, v in means.items()})
                row.update({f"bluff[{k}]": float(np.mean(v)) for k, v in bluffs.items()})
                row["model_spread_p_lose"] = max(means.values()) - min(means.values())
                rows.append(row)
    return rows
