"""Run the WebPPL opponent model from Python.

WebPPL has no built-in file reading, so the inputs are prepended to the model
source as a `var data = {...}` line and run with the locally installed webppl.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import inference as _inf
from .inference import Posterior, Prior, TestHand, hand_groups, history_counts
from .opponent import PastHand

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "webppl" / "opponent_model.wppl"


def model_inputs(history: list[PastHand], test: TestHand | None, prior: Prior) -> dict:
    return {
        "grid": _inf.GRID.tolist(),
        "prior": {"b": list(prior.b), "v": list(prior.v)},
        "counts": history_counts(history).tolist(),
        "groups": [asdict(g) for g in hand_groups(test)] if test else [],
        "actions": list(test.opponent_actions) if test else [],
    }


def infer_webppl(history: list[PastHand], test: TestHand | None, prior: Prior = Prior()) -> Posterior:
    source = f"var data = {json.dumps(model_inputs(history, test, prior))}\n" + MODEL.read_text()
    with tempfile.NamedTemporaryFile("w", suffix=".wppl", delete=False) as f:
        f.write(source)
        path = f.name
    try:
        proc = subprocess.run(
            ["npx", "--no-install", "webppl", path], cwd=ROOT, capture_output=True, text=True, check=True,
        )
    finally:
        Path(path).unlink(missing_ok=True)
    line = next(l for l in proc.stdout.splitlines() if l.startswith("RESULT "))
    out = json.loads(line[len("RESULT "):])
    nan3 = np.full(3, np.nan)
    return Posterior(
        b_marginal=np.array(out["b"]),
        v_marginal=np.array(out["v"]),
        hand_class=np.array(out.get("hand_class", nan3)),
        outcome=np.array(out.get("outcome", nan3)),
        joint_theta=np.full((len(_inf.GRID), len(_inf.GRID)), np.nan),
    )
