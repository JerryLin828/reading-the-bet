"""Export stimuli for the browser experiment (experiment/stimuli/).

Copies each stimuli/version_<k>.json without the model predictions (those stay
in the analysis files), and adds a practice hand and example hands for the
tutorial. Run after scripts/make_stimuli.py.

Usage: python scripts/export_experiment.py
"""

import json
from pathlib import Path

import numpy as np

from bluff.cards import card_to_str
from bluff.evaluator import CATEGORY_NAMES, category, describe, score
from bluff.scenarios import BET_BET, COVER_STORIES, TRUE_STYLE, build_scenario
from bluff.stimuli import opponent_history, sample_test_hand

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "stimuli", ROOT / "experiment" / "stimuli"
CLIENT_FIELDS = ("id", "part", "condition", "opponent_name", "cover_story", "history", "test", "answer", "benchmarks")


def practice_scenario() -> dict:
    """One short, easy hand used only to teach the interface (not analyzed)."""
    rng = np.random.default_rng([2026, 12, 1])
    test = sample_test_hand(rng, "big", BET_BET)  # a big hand: a fun, easy start
    history = opponent_history(rng, "A", 3, 1)
    s = build_scenario("practice", 0, {"practice": True}, history, test, COVER_STORIES["none"][1],
                       None, TRUE_STYLE["bets were strong"], "Moth", rng)
    return {k: s[k] for k in CLIENT_FIELDS}


def example_hands() -> list[dict]:
    """Two example three-card hands of each type, best type first, for the tutorial."""
    rng = np.random.default_rng(7)
    found: dict[int, list] = {c: [] for c in range(6)}
    while any(len(v) < 2 for v in found.values()):
        hand = tuple(int(c) for c in rng.choice(52, 3, replace=False))
        cat = category(*hand)
        if len(found[cat]) < 2:
            found[cat].append(hand)
    out = []
    for cat in sorted(found, reverse=True):
        for hand in sorted(found[cat], key=lambda h: -score(*h)):
            out.append({"cards": [card_to_str(c) for c in sorted(hand, key=lambda c: -c)],
                        "name": describe(*hand), "type": CATEGORY_NAMES[cat]})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    versions = sorted(SRC.glob("version_*.json"))
    if not versions:
        raise SystemExit("no stimuli found: run scripts/make_stimuli.py first")
    for path in versions:
        v = json.loads(path.read_text())
        client = {
            "version": v["version"],
            "git_commit": v.get("git_commit", "unknown"),
            "comprehension": v["comprehension"],
            "practice": practice_scenario(),
            "examples": example_hands(),
            "scenarios": [{k: s[k] for k in CLIENT_FIELDS} for s in v["scenarios"]],
        }
        (OUT / path.name).write_text(json.dumps(client, indent=1))
        print(f"{path.name}: {len(client['scenarios'])} scenarios -> {OUT / path.name}")
    # The browser loads stimuli with fetch(); list the versions it can choose from.
    (OUT / "index.json").write_text(json.dumps({"versions": [p.name for p in versions]}))


if __name__ == "__main__":
    main()
