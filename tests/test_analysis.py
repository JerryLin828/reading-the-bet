import subprocess
import sys
from pathlib import Path

import pytest

from bluff.analysis import compare_models
from bluff.data import clean, load_sessions
from bluff.predict import load_scenarios, predict

ROOT = Path(__file__).resolve().parents[1]


def simulate(tmp_path, model, n=10, param=None, seed=0):
    out = tmp_path / model
    cmd = [sys.executable, str(ROOT / "scripts" / "simulate_participants.py"), "--model", model,
           "--n", str(n), "--seed", str(seed), "--out", str(out)]
    if param is not None:
        cmd += ["--param", str(param)]
    subprocess.run(cmd, check=True, capture_output=True, cwd=ROOT)
    return out


def test_scenarios_rebuild_from_stimuli():
    for v in (0, 1):
        sc = load_scenarios(v)
        assert len(sc) == 12
        assert sum(len(s.history) > 0 for s in sc.values()) == 8


def test_predictions_are_valid():
    for model in ("full", "forgetting", "heuristic", "fixed"):
        for sid in load_scenarios(0):
            p_win, bluff, dev = predict(model, 7.0 if model != "forgetting" else 0.8, 0, sid)
            assert 0 <= p_win <= 1 and 0 <= bluff <= 1 and abs(dev) < 20


def test_cleaning_removes_tests_and_exclusions(tmp_path):
    people, trials, report = clean(load_sessions(simulate(tmp_path, "full")))
    assert report["files"] == 13
    assert report["removed"] == {"test: opened with ?v=": 1}
    assert report["excluded"] == {"comprehension < 3/4": 1, "failed attention check": 1}
    assert len(people) == 10 and len(trials) == 120
    assert set(trials.participant_id) == set(people.participant_id)


@pytest.mark.parametrize("generator,expected", [("full", "full"), ("heuristic", ("heuristic", "fixed"))])
def test_model_comparison_recovers_generator(tmp_path, generator, expected):
    _, trials, _ = clean(load_sessions(simulate(tmp_path, generator, n=16, seed=4)))
    best, _ = compare_models(trials)
    top = best.iloc[0].model
    assert top in (expected if isinstance(expected, tuple) else (expected, "forgetting" if expected == "full" else expected))
