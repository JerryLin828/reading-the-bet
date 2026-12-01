import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_export_writes_client_stimuli():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "export_experiment.py")], check=True, cwd=ROOT,
                   capture_output=True)
    out = ROOT / "experiment" / "stimuli"
    index = json.loads((out / "index.json").read_text())
    assert index["versions"]
    for name in index["versions"]:
        client = json.loads((out / name).read_text())
        source = json.loads((ROOT / "stimuli" / name).read_text())
        assert [s["id"] for s in client["scenarios"]] == [s["id"] for s in source["scenarios"]]
        for s in client["scenarios"] + [client["practice"]]:
            assert "predictions" not in s  # model predictions stay out of the browser
            assert {"history", "test", "answer", "opponent_name"} <= set(s)
        types = [e["type"] for e in client["examples"]]
        assert types[0] == "straight flush" and types[-1] == "high card" and len(set(types)) == 6
