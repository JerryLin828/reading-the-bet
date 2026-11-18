import json

import pytest

from bluff.cards import card_from_str, cards
from bluff.evaluator import describe
from bluff.game import BET
from bluff.scenarios import StimulusConfig, build_version

CFG = StimulusConfig(candidates_per_condition=3, part2_lengths=(3,))


@pytest.fixture(scope="module")
def version():
    return build_version(CFG, 0)


def test_describe():
    assert describe(*cards("Kc Kd 3h")) == "pair of kings"
    assert describe(*cards("6c 6d 6h")) == "three sixes"
    assert describe(*cards("Ac 2d 3h")) == "straight to the three"
    assert describe(*cards("2s 9s Js")) == "jack-high flush"
    assert describe(*cards("Ac 9d 2h")) == "ace high"


def test_scenario_counts_and_parts(version):
    parts = [s["part"] for s in version["scenarios"]]
    assert parts.count(1) == 4 and parts.count(2) == 6  # 2 frequencies x opponents A, B, C


def test_reproducible_and_json_serializable(version):
    again = build_version(CFG, 0)
    assert json.dumps(version, sort_keys=True) == json.dumps(again, sort_keys=True)


def test_versions_differ():
    assert build_version(CFG, 1)["scenarios"][0]["test"] != build_version(CFG, 0)["scenarios"][0]["test"]


def test_cards_are_consistent(version):
    for s in version["scenarios"]:
        t = s["test"]
        visible = {card_from_str(c) for c in t["own_cards"] + [t["shared"]]}
        answer = {card_from_str(c) for c in s["answer"]["opponent_cards"]}
        assert len(visible) == 3 and len(answer) == 2 and not visible & answer
        for h in s["history"]:
            used = h["opponent_cards"] + h["other_cards"] + [h["shared"]]
            assert len(set(used)) == 5


def test_history_matches_condition(version):
    for s in version["scenarios"]:
        if s["part"] != 2:
            continue
        c = s["condition"]
        bets = [h for h in s["history"] if h["opponent_actions"] == [BET, BET]]
        expected = round((1 / 3 if c["bet_frequency"] == "low" else 2 / 3) * c["n_hands"])
        assert len(s["history"]) == c["n_hands"] and len(bets) == expected


def test_predictions_present_for_all_models(version):
    for s in version["scenarios"]:
        assert set(s["predictions"]) == {"full Bayesian", "fixed style", "frequency heuristic", "forgetting"}
        for p in s["predictions"].values():
            assert sum(p["outcome"]) == pytest.approx(1, abs=1e-3)


def test_pot_accounting(version):
    for s in version["scenarios"]:
        t = s["test"]
        # Both ante 1; a round-1 bet of 2 was called; the opponent then bets 4.
        r1 = 2 if t["opponent_actions"][0] == BET else 0
        assert t["to_call"] == 4 and t["pot_before_call"] == 2 + 2 * r1 + 4


def test_comprehension_answers(version):
    from bluff.evaluator import score
    for item in version["comprehension"]:
        sa = score(*(card_from_str(c) for c in item["hand_a"]))
        sb = score(*(card_from_str(c) for c in item["hand_b"]))
        assert item["answer"] == ("a" if sa > sb else "b")
