import json

import pytest

from bluff.cards import card_from_str, cards
from bluff.evaluator import describe
from bluff.game import BET
from bluff.scenarios import StimulusConfig, build_version

CFG = StimulusConfig(candidates_per_condition=3, part2_lengths=(4,))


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
    assert parts.count(1) == 4 and parts.count(2) == 5  # A, B, C at one length + extra B and C (test config)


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
        assert len(s["history"]) == c["n_hands"] and len(bets) == c["n_hands"] // 2


def test_predictions_present_for_all_models(version):
    for s in version["scenarios"]:
        assert set(s["predictions"]) == {"full Bayesian", "fixed style", "frequency heuristic", "forgetting"}
        for p in s["predictions"].values():
            assert sum(p["outcome"]) == pytest.approx(1, abs=1e-3)


def test_pot_accounting(version):
    for s in version["scenarios"]:
        t = s["test"]
        # Both ante 1 and the round-1 bet of 2 was called: 3 each before round 2.
        if t["decision"] == "call_fold":
            assert (t["my_paid"], t["opp_paid"], t["to_call"]) == (3, 7, 4)
        else:
            assert (t["my_paid"], t["opp_paid"], t["to_call"]) == (3, 3, 0)
        assert t["pot"] == t["my_paid"] + t["opp_paid"]


def test_design_balance():
    for v in (0, 1):
        full = build_version(StimulusConfig(candidates_per_condition=2), v)
        p2 = [s for s in full["scenarios"] if s["part"] == 2]
        assert len(full["scenarios"]) == 12 and len(p2) == 8
        for opp in "ABC":
            acts = {s["condition"]["test_actions"] for s in p2 if s["condition"]["opponent"] == opp}
            assert acts == {"bet-bet", "bet-check"}
        for opp in "BC":  # both actions after 12 shown hands
            acts = sorted(s["condition"]["test_actions"] for s in p2
                          if s["condition"]["opponent"] == opp and s["condition"]["n_hands"] == 12)
            assert acts == ["bet-bet", "bet-check"]
        assert sorted(s["condition"]["hand_kind"] for s in p2) == ["high"] * 4 + ["pair"] * 4
        for s in full["scenarios"]:
            kind, name = s["condition"]["hand_kind"], s["test"]["own_hand"]
            if kind == "pair":
                assert name.startswith("pair of")
            if kind == "high":
                assert name.endswith(" high") and "flush" not in name
            if kind == "big":
                assert "flush" in name or "straight" in name


def test_comprehension_answers(version):
    from bluff.evaluator import score
    for item in version["comprehension"]:
        sa = score(*(card_from_str(c) for c in item["hand_a"]))
        sb = score(*(card_from_str(c) for c in item["hand_b"]))
        assert item["answer"] == ("a" if sa > sb else "b")


def test_history_hands_carry_strength(version):
    from bluff.opponent import STRONG, WEAK, bucket
    for s in version["scenarios"]:
        for h in s["history"]:
            assert 0 <= h["opponent_strength"] <= 1
            # Constructed histories use only hands that are weak or strong after the shared card.
            assert bucket(h["opponent_strength"]) in (WEAK, STRONG)
