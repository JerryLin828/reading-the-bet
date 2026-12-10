"""Load and clean participant data files from the online experiment.

Each file (as saved by DataPipe) is one finished session: a JSON list of jsPsych
records. `clean` returns one table of participants and one of poker trials,
plus a report of everything removed and why.

Removed as tests (never analyzed):
  - version_source == "url": the study was opened with ?v=, which only the team does
  - "TEST" in an open-ended answer
  - started before `launch_time`, if given
  - a repeated participant_id (the first file is kept)
Excluded (real participants, decided before looking at the data):
  - fewer than 3 of 4 comprehension questions right
  - failed the attention check
Flagged but kept (report and check robustness):
  - left both sliders untouched on every scored hand
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

MIN_COMPREHENSION = 3


def load_sessions(folder: Path) -> list[dict]:
    sessions = []
    for path in sorted(Path(folder).glob("*.json")):
        records = json.loads(path.read_text())
        if isinstance(records, dict):  # tolerate a wrapped format
            records = records.get("trials", records.get("data", []))
        sessions.append({"file": path.name, "records": records})
    return sessions


def _first(records, task):
    return next((r for r in records if r.get("task") == task), None)


def _participant(file: str, records: list[dict]) -> dict:
    base = records[0] if records else {}
    background = (_first(records, "background") or {}).get("response") or {}
    debrief = (_first(records, "debrief_questions") or {}).get("response") or {}
    comp = [r for r in records if r.get("task") == "comprehension"]
    attention = _first(records, "attention")
    poker = [r for r in records if r.get("task") == "poker"]
    untouched = [r for r in poker if not any((r.get("slider_moves") or {}).values())]
    texts = " ".join(str(v) for v in debrief.values() if v)
    return {
        "file": file,
        "participant_id": base.get("participant_id"),
        "version": base.get("stimulus_version"),
        "version_source": base.get("version_source"),
        "stimulus_commit": base.get("stimulus_commit"),
        "started_at": base.get("started_at"),
        "poker_experience": background.get("poker_experience"),
        "knows_rankings": background.get("knows_rankings"),
        "comprehension_correct": int(sum(bool(r.get("correct")) for r in comp)),
        "attention_passed": bool(attention and attention.get("passed")),
        "n_poker": len(poker),
        "duration_min": round(max((r.get("time_elapsed", 0) for r in records), default=0) / 60000, 2),
        "median_decision_s": round(float(np.median([r["rt_decision_ms"] for r in poker])) / 1000, 2) if poker else np.nan,
        "all_sliders_untouched": bool(poker) and len(untouched) == len(poker),
        "strategy": debrief.get("strategy", ""),
        "confusing": debrief.get("confusing", ""),
        "_mentions_test": "TEST" in texts,
    }


def _trial_rows(participant_id: str, version, records: list[dict]) -> list[dict]:
    rows = []
    for r in records:
        if r.get("task") != "poker":
            continue
        c = r.get("condition") or {}
        moves = r.get("slider_moves") or {}
        rows.append({
            "participant_id": participant_id,
            "version": version,
            "scenario_id": r["scenario_id"],
            "part": r["part"],
            "trial_index": r.get("trial_index"),
            "cover_story": c.get("cover_story"),
            "opponent": c.get("opponent"),
            "n_hands": c.get("n_hands", 0),
            "test_actions": c.get("test_actions"),
            "hand_kind": c.get("hand_kind"),
            "decision_type": r["decision_type"],
            "win_rating": r["win_rating"],
            "bluff_rating": r["bluff_rating"],
            "p_win": r["p_win"],
            "p_bluff": r["p_bluff"],
            "choice": r["choice"],
            "aggressive": r["choice"] in ("call", "bet"),  # call vs fold, bet vs check
            "chips": r["chips"],
            "outcome": r["outcome"],
            "rt_history_ms": r.get("rt_history_ms"),
            "rt_decision_ms": r.get("rt_decision_ms"),
            "win_moved": bool(moves.get("win")),
            "bluff_moved": bool(moves.get("bluff")),
        })
    return rows


def clean(sessions: list[dict], launch_time: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    people = pd.DataFrame([_participant(s["file"], s["records"]) for s in sessions])
    report = {"files": len(people)}
    if people.empty:
        return people, pd.DataFrame(), report

    reasons = pd.Series("", index=people.index)
    reasons[people.version_source == "url"] = "test: opened with ?v="
    reasons[(reasons == "") & people._mentions_test] = "test: TEST in answers"
    if launch_time:
        early = pd.to_datetime(people.started_at, utc=True) < pd.Timestamp(launch_time, tz="UTC")
        reasons[(reasons == "") & early] = "test: before launch"
    reasons[(reasons == "") & people.participant_id.duplicated()] = "duplicate participant_id"
    people["removed"] = reasons
    report["removed"] = reasons[reasons != ""].value_counts().to_dict()

    real = people[people.removed == ""].copy()
    exclusion = pd.Series("", index=real.index)
    exclusion[real.comprehension_correct < MIN_COMPREHENSION] = f"comprehension < {MIN_COMPREHENSION}/4"
    exclusion[(exclusion == "") & ~real.attention_passed] = "failed attention check"
    real["excluded"] = exclusion
    report["real_participants"] = len(real)
    report["excluded"] = exclusion[exclusion != ""].value_counts().to_dict()

    kept = real[real.excluded == ""].drop(columns="_mentions_test")
    report["analyzed_participants"] = len(kept)
    report["versions"] = kept.version.value_counts().sort_index().to_dict()
    report["flag_all_sliders_untouched"] = int(kept.all_sliders_untouched.sum())
    report["experience"] = kept.poker_experience.value_counts().to_dict()

    by_file = {s["file"]: s["records"] for s in sessions}
    trials = pd.DataFrame([row for _, p in kept.iterrows()
                           for row in _trial_rows(p.participant_id, p.version, by_file[p.file])])
    report["analyzed_trials"] = len(trials)
    return kept.reset_index(drop=True), trials, report
