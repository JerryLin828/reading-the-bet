"""Build hand-score and hand-strength tables into data/.

Writes data/tables.npz for Python and data/tables.json for WebPPL.
Usage: python scripts/build_strength_tables.py
"""

import json
import time
from pathlib import Path

import numpy as np

from bluff.strength import build

DATA = Path(__file__).resolve().parent.parent / "data"


def to_list(a: np.ndarray, digits: int | None = None) -> list:
    flat = a.ravel().astype(float)
    if digits is not None:
        flat = np.round(flat, digits)
    return [None if np.isnan(x) else (int(x) if digits is None else float(x)) for x in flat]


def main():
    t0 = time.time()
    tables = build(DATA)
    # WebPPL reads flat arrays: index [c1, c2, s] as (c1 * 52 + c2) * 52 + s.
    payload = {
        "card_encoding": "card = (rank - 2) * 4 + suit; rank 2..14, suit 0..3 (c, d, h, s)",
        "scores": to_list(np.where(tables["scores"] < 0, np.nan, tables["scores"])),
        "categories": to_list(np.where(tables["categories"] < 0, np.nan, tables["categories"])),
        "round1": to_list(tables["round1"], 5),
        "round2": to_list(tables["round2"], 5),
    }
    with open(DATA / "tables.json", "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"wrote {DATA / 'tables.npz'} and {DATA / 'tables.json'} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
