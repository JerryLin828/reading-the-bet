"""Run the robustness sweeps (S1-S6) and write tables, figures and a summary.

Usage:
  python scripts/run_sweeps.py           # full run -> results/sweeps/
  python scripts/run_sweeps.py --quick   # smoke run -> results/quick/sweeps/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # shares plotting helpers with run_simulations.py

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from bluff.sweeps import ALL_SWEEPS, SweepConfig  # noqa: E402
from run_simulations import GRID_INK, INK_2, MODEL_COLOR, git_commit, summarize, write_csv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_ORDER = ["full Bayesian", "forgetting", "frequency heuristic", "fixed style"]


def gap_summary(rows: list[dict]) -> list[dict]:
    """Mean gap and 2.5/97.5 percentiles over stimulus seeds, per sweep x setting x length x model."""
    stats = summarize(rows, ["sweep", "setting", "n_hands", "model"], "gap")
    bluff = summarize(rows, ["sweep", "setting", "n_hands", "model"], "bluff_gap")
    out = []
    for (sweep, setting, n, model), (m, lo, hi) in stats.items():
        out.append({"sweep": sweep, "setting": setting, "n_hands": n, "model": model,
                    "gap_mean": round(m, 4), "gap_lo": round(lo, 4), "gap_hi": round(hi, 4),
                    "bluff_gap_mean": round(bluff[(sweep, setting, n, model)][0], 4)})
    return out


def plot_gaps(summary: list[dict], path: Path):
    sweeps = ["S1 cutoffs", "S2 prior", "S3 opponent B", "S4 test hands"]
    titles = {"S1 cutoffs": "S1. Weak / strong cutoffs", "S2 prior": "S2. Prior on style",
              "S3 opponent B": "S3. How extreme opponent B is", "S4 test hands": "S4. Test-hand strength range"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, sw in zip(axes.ravel(), sweeps):
        rows = [r for r in summary if r["sweep"] == sw]
        n_max = max(r["n_hands"] for r in rows)
        rows = [r for r in rows if r["n_hands"] == n_max]
        settings = list(dict.fromkeys(r["setting"] for r in rows))
        y = np.arange(len(settings))[::-1]
        for j, model in enumerate(MODEL_ORDER):
            pts = {r["setting"]: r for r in rows if r["model"] == model}
            off = (j - 1.5) * 0.15
            xs = [pts[s]["gap_mean"] for s in settings]
            lo = [pts[s]["gap_mean"] - pts[s]["gap_lo"] for s in settings]
            hi = [pts[s]["gap_hi"] - pts[s]["gap_mean"] for s in settings]
            ax.errorbar(xs, y + off, xerr=[lo, hi], fmt="o", ms=6, color=MODEL_COLOR[model],
                        ecolor=MODEL_COLOR[model], elinewidth=1.2, capsize=0, label=model,
                        markeredgecolor="white", markeredgewidth=1)
        ax.axvline(0, color=INK_2, lw=1)
        ax.set_yticks(y, settings, fontsize=8)
        ax.set_xlim(-0.15, 0.85)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{titles[sw]} ({n_max} hands of history)", loc="left")
        ax.set_xlabel("A/B gap in P(observer loses)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("Robustness: the explaining-away gap (A minus B) under other settings. "
                 "Dot: mean; bar: 2.5-97.5 percentile over card draws.", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_style_grid(rows: list[dict], path: Path):
    stats = summarize(rows, ["model", "true_b", "true_v"], "abs_error")
    bs, vs = sorted({r["true_b"] for r in rows}), sorted({r["true_v"] for r in rows})
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
    for ax, model in zip(axes, MODEL_ORDER):
        grid = np.array([[stats[(model, b, v)][0] for b in bs] for v in vs])
        im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=0.45, origin="lower", aspect="auto")
        for i, v in enumerate(vs):
            for j, b in enumerate(bs):
                val = grid[i, j]
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if val > 0.28 else "#0b0b0b")
        ax.set_xticks(range(len(bs)), bs)
        ax.set_yticks(range(len(vs)), vs)
        ax.set_xlabel("true bluffing tendency b")
        ax.set_title(model)
        ax.grid(False)
    axes[0].set_ylabel("true value-betting tendency v")
    fig.colorbar(im, ax=axes, shrink=0.85, label="mean |error| in b")
    fig.suptitle("S5. Error in the estimated bluffing tendency after 30 randomly dealt, shown hands "
                 "(mean over sessions)", fontsize=10, x=0.01, ha="left")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cfg = SweepConfig.quick() if args.quick else SweepConfig()
    out = ROOT / "results" / ("quick/sweeps" if args.quick else "sweeps")
    (out / "figures").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    results, timings = {}, {}
    for name, fn in ALL_SWEEPS.items():
        t = time.time()
        results[name] = fn(cfg)
        timings[name] = round(time.time() - t, 1)
        write_csv(results[name], out / "tables" / f"{name}.csv")
        print(f"{name}: {len(results[name])} rows in {timings[name]}s")

    gap_rows = [r for k in ("s1", "s2", "s3", "s4", "s6") for r in results[k]]
    summary = gap_summary(gap_rows)
    write_csv(summary, out / "tables" / "gap_summary.csv")
    plot_gaps(summary, out / "figures" / "fig_sweeps_gap.png")
    plot_style_grid(results["s5"], out / "figures" / "fig_s5_style_grid.png")

    s5 = summarize(results["s5"], ["model"], "abs_error")
    metrics = {
        "config": asdict(cfg), "git_commit": git_commit(), "runtime_s": round(time.time() - t0, 1),
        "timings_s": timings,
        "gap_at_longest_history": {
            f"{r['sweep']} | {r['setting']} | {r['model']}": r["gap_mean"]
            for r in summary
            if r["n_hands"] == max(x["n_hands"] for x in summary if x["sweep"] == r["sweep"])
        },
        "s5_mean_abs_error_in_b": {m: round(v[0], 3) for (m,), v in s5.items()},
    }
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"done in {metrics['runtime_s']}s -> {out}")


if __name__ == "__main__":
    main()
