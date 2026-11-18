"""Hand-strength tables.

Strength is the probability of beating a uniformly random opponent hand,
counting ties as half a win.

- round2[c1, c2, s]: strength of private cards (c1, c2) once the shared card s
  is known, against the 1,176 opponent hands that use none of the three cards.
- round1[c1, c2]: strength before the shared card, i.e. round2 averaged over
  the 50 possible shared cards.

Invalid entries (repeated cards) are NaN. Both tables are symmetric in c1, c2.
"""

from __future__ import annotations

from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from .evaluator import category, score

N_OPPONENT_HANDS = 1176  # C(49, 2)
PAIRS = np.array(list(combinations(range(52), 2)))  # 1,326 private-card pairs


def score_and_category_tables() -> tuple[np.ndarray, np.ndarray]:
    scores = np.full((52, 52, 52), -1, dtype=np.int32)
    cats = np.full((52, 52, 52), -1, dtype=np.int8)
    for hand in combinations(range(52), 3):
        sc, cat = score(*hand), category(*hand)
        for p in permutations(hand):
            scores[p] = sc
            cats[p] = cat
    return scores, cats


def strength_tables(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = PAIRS[:, 0], PAIRS[:, 1]
    disjoint = (
        (a[:, None] != a[None, :]) & (a[:, None] != b[None, :])
        & (b[:, None] != a[None, :]) & (b[:, None] != b[None, :])
    )
    round2 = np.full((52, 52, 52), np.nan)
    for s in range(52):
        keep = (a != s) & (b != s)
        idx = np.flatnonzero(keep)
        own = scores[a[idx], b[idx], s]
        diff = own[:, None] - own[None, :]
        mask = disjoint[np.ix_(idx, idx)]
        n_opp = mask.sum(axis=1)
        assert np.all(n_opp == N_OPPONENT_HANDS)
        wins = ((diff > 0) & mask).sum(axis=1) + 0.5 * ((diff == 0) & mask).sum(axis=1)
        strength = wins / N_OPPONENT_HANDS
        round2[a[idx], b[idx], s] = strength
        round2[b[idx], a[idx], s] = strength

    valid = ~np.isnan(round2)
    with np.errstate(invalid="ignore"):  # c1 == c2 has no valid entries
        round1 = np.where(valid, round2, 0).sum(axis=2) / valid.sum(axis=2)
    return round1, round2


def build(out_dir: Path) -> dict[str, np.ndarray]:
    scores, cats = score_and_category_tables()
    round1, round2 = strength_tables(scores)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "tables.npz", scores=scores, categories=cats, round1=round1, round2=round2)
    return {"scores": scores, "categories": cats, "round1": round1, "round2": round2}


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_TABLES: dict[str, np.ndarray] | None = None


def get_tables() -> dict[str, np.ndarray]:
    """Tables from data/tables.npz, building them first if they are missing."""
    global _TABLES
    if _TABLES is None:
        path = DATA_DIR / "tables.npz"
        _TABLES = load(path) if path.exists() else build(DATA_DIR)
    return _TABLES
