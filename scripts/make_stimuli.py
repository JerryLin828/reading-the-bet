"""Generate experiment scenarios with model predictions.

Writes stimuli/version_<k>.json (one file per counterbalanced version) and
stimuli/summary.csv (one row per scenario).

Usage: python scripts/make_stimuli.py [--seed 0] [--versions 2]
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

from bluff.scenarios import StimulusConfig, build_version

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--versions", type=int, default=2)
    args = ap.parse_args()
    cfg = StimulusConfig(seed=args.seed, n_versions=args.versions)
    out = ROOT / "stimuli"
    out.mkdir(exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip() or "unknown"

    rows = []
    for v in range(cfg.n_versions):
        version = build_version(cfg, v)
        version["git_commit"] = commit
        with open(out / f"version_{v}.json", "w") as f:
            json.dump(version, f, indent=1)
        for s in version["scenarios"]:
            cond = {f"cond_{k}": "" for k in ("cover_story", "n_hands", "opponent", "shown_hands", "test_actions", "hand_kind")}
            cond.update({f"cond_{k}": val for k, val in s["condition"].items()})
            rows.append({
                "id": s["id"], "part": s["part"], **cond,
                "opponent_name": s["opponent_name"], "n_history": len(s["history"]),
                "own_hand": s["test"]["own_hand"], "own_strength": s["test"]["own_strength"],
                **{f"p_lose[{m}]": p["outcome"][2] for m, p in s["predictions"].items()},
                "model_spread_p_lose": s["model_spread_p_lose"],
                "answer_outcome": s["answer"]["observer_outcome"],
            })
        print(f"version {v}: {len(version['scenarios'])} scenarios, "
              f"{sum(len(s['history']) for s in version['scenarios'])} history hands to read")

    fields = []
    for r in rows:  # union of columns, in first-seen order
        fields += [k for k in r if k not in fields]
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
