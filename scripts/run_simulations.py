"""Run the seeded simulation experiments (E1-E4) and write tables and figures.

Usage:
  python scripts/run_simulations.py            # full run into results/
  python scripts/run_simulations.py --quick    # small smoke run into results/quick/
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from bluff.experiments import (  # noqa: E402
    STYLES, Config, e1_explaining_away, e2_learning, e3_prior, e4_conditions,
)
from bluff.models import ALL_MODELS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Categorical slots 1-4 from the dataviz reference palette (validated, light mode).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK_2, GRID_INK = "#0b0b0b", "#52514e", "#e4e3df"
MODEL_COLOR = {m.name: SERIES[i] for i, m in enumerate(ALL_MODELS)}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
    "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID_INK, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
    "axes.titleweight": "bold", "legend.frameon": False, "figure.dpi": 150,
})


def write_csv(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(rows, keys, value):
    """Mean and 2.5/97.5 percentiles of `value` over independent seeds, grouped by keys."""
    groups: dict[tuple, list[float]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r[value])
    return {k: (float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in groups.items()}


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=8, color=INK_2)
    ax.plot([x], [y], "o", ms=4, color=color)


def plot_e1(rows, path: Path):
    stats = summarize(rows, ["model", "history", "n_hands"], "p_lose")
    histories = sorted({r["history"] for r in rows})
    fig, axes = plt.subplots(1, len(ALL_MODELS), figsize=(12, 3.4), sharey=True)
    for ax, model in zip(axes, ALL_MODELS):
        ends = []
        for color, h in zip(SERIES[:3], histories):
            xs = sorted({k[2] for k in stats if k[0] == model.name and k[1] == h})
            m, lo, hi = (np.array([stats[(model.name, h, x)][i] for x in xs]) for i in range(3))
            ax.fill_between(xs, lo, hi, color=color, alpha=0.15, lw=0)
            ax.plot(xs, m, color=color, lw=2, label=h)
            ends.append((xs[-1], m[-1], h.split(":")[0], color))
        # Lines that end within 0.03 of each other share one label ("A = B = C").
        groups: list[list[tuple]] = []
        for e in sorted(ends, key=lambda e: e[1]):
            if groups and abs(groups[-1][-1][1] - e[1]) < 0.03:
                groups[-1].append(e)
            else:
                groups.append([e])
        for g in groups:
            name = " = ".join(sorted(e[2] for e in g))
            end_label(ax, g[-1][0], np.mean([e[1] for e in g]), name, g[-1][3])
        ax.set_title(model.name)
        ax.set_xlabel("hands of history")
    axes[0].set_ylabel("P(observer's hand loses)")
    axes[1].legend(loc="lower center", fontsize=8)  # the fixed-style panel has room
    fig.suptitle("E1. Same betting rate, different shown cards: only learners that use the cards tell A, B and C apart",
                 fontsize=10, x=0.01, ha="left")
    fig.text(0.01, -0.02, "Opponent bets both rounds of the test hand. Line: mean over 12 test hands; "
             "band: 2.5-97.5 percentile over independent card draws.", fontsize=8, color=INK_2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_e2(rows, path: Path):
    stats = summarize(rows, ["style", "model", "n_hands"], "b_estimate")
    fig, axes = plt.subplots(1, len(STYLES), figsize=(12, 3.4), sharey=True)
    for ax, (style_name, style) in zip(axes, STYLES.items()):
        ax.axhline(style.b, color=INK_2, lw=1, ls="--")
        ax.annotate(f"true b = {style.b}", (0, style.b), xytext=(2, 4), textcoords="offset points",
                    fontsize=8, color=INK_2)
        for model in ALL_MODELS:
            xs = sorted({k[2] for k in stats if k[0] == style_name and k[1] == model.name})
            m, lo, hi = (np.array([stats[(style_name, model.name, x)][i] for x in xs]) for i in range(3))
            c = MODEL_COLOR[model.name]
            ax.fill_between(xs, lo, hi, color=c, alpha=0.10, lw=0)
            ax.plot(xs, m, color=c, lw=2, label=model.name)
        ax.set_title(f"{style_name} opponent (b={style.b}, v={style.v})")
        ax.set_xlabel("hands observed")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("estimated bluffing tendency b")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("E2. Learning an opponent's bluffing tendency from randomly dealt, always-shown hands",
                 fontsize=10, x=0.01, ha="left")
    fig.text(0.01, -0.02, "Line: mean over independent sessions; band: 2.5-97.5 percentile over sessions.",
             fontsize=8, color=INK_2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_e3(rows, path: Path):
    stats = summarize(rows, ["history", "prior", "n_hands"], "p_lose")
    histories = sorted({r["history"] for r in rows})
    priors = ["default prior", 'told "bluffs a lot"']
    fig, axes = plt.subplots(1, len(histories), figsize=(4 * len(histories), 3.4), sharey=True)
    for ax, h in zip(axes, histories):
        for color, p in zip(SERIES[:2], priors):
            xs = sorted({k[2] for k in stats if k[0] == h and k[1] == p})
            m, lo, hi = (np.array([stats[(h, p, x)][i] for x in xs]) for i in range(3))
            ax.fill_between(xs, lo, hi, color=color, alpha=0.15, lw=0)
            ax.plot(xs, m, color=color, lw=2, marker="o", ms=4, label=p)
        ax.set_title(f"opponent {h}")
        ax.set_xlabel("hands of history")
        ax.set_xticks(sorted({k[2] for k in stats}))
    axes[0].set_ylabel("P(observer's hand loses)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("E3. A cover story matters most when there is little history (full Bayesian model)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_e4(rows, path: Path):
    fig, ax = plt.subplots(figsize=(8, 5.6))
    labels = [f"{r['n_hands']} hands, {r['bet_frequency']} betting, {r['opponent']}: {r['shown_hands']}"
              for r in rows]
    y = np.arange(len(rows))[::-1]
    for i, model in enumerate(ALL_MODELS):
        xs = [r[f"p_lose[{model.name}]"] for r in rows]
        ax.plot(xs, y, "o", ms=7, color=MODEL_COLOR[model.name], label=model.name,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    for yi, r in zip(y, rows):
        vals = [r[f"p_lose[{m.name}]"] for m in ALL_MODELS]
        ax.plot([min(vals), max(vals)], [yi, yi], color=GRID_INK, lw=2, zorder=1)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlabel("P(observer's hand loses) after the opponent bets twice")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8)
    fig.suptitle("E4. Candidate study conditions (wider gap = models easier to tell apart)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small smoke run")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = Config.quick(args.seed) if args.quick else Config(seed=args.seed)
    out = ROOT / "results" / ("quick" if args.quick else "full")
    figs, tables = out / "figures", out / "tables"
    figs.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    timings, results = {}, {}
    for name, fn in [("e1", e1_explaining_away), ("e2", e2_learning), ("e3", e3_prior), ("e4", e4_conditions)]:
        t = time.time()
        results[name] = fn(cfg)
        timings[name] = round(time.time() - t, 1)
        write_csv(results[name], tables / f"{name}.csv")
        print(f"{name}: {len(results[name])} rows in {timings[name]}s")

    plot_e1(results["e1"], figs / "fig_e1_explaining_away.png")
    plot_e2(results["e2"], figs / "fig_e2_learning.png")
    plot_e3(results["e3"], figs / "fig_e3_prior.png")
    plot_e4(results["e4"], figs / "fig_e4_conditions.png")

    e1 = summarize(results["e1"], ["model", "history", "n_hands"], "p_lose")
    n_max = max(cfg.e1_lengths)
    e2 = summarize(results["e2"], ["style", "model", "n_hands"], "b_estimate")
    metrics = {
        "config": asdict(cfg),
        "git_commit": git_commit(),
        "runtime_s": round(time.time() - t0, 1),
        "timings_s": timings,
        "e1_p_lose_at_max_history": {
            f"{m.name} | {h}": round(e1[(m.name, h, n_max)][0], 3)
            for m in ALL_MODELS for h in sorted({r["history"] for r in results["e1"]})
        },
        "e2_b_estimate_after_all_hands": {
            f"{s} | {m.name}": round(e2[(s, m.name, cfg.e2_hands)][0], 3) for s in STYLES for m in ALL_MODELS
        },
        "e4_model_spread": {
            f"{r['n_hands']} hands, {r['bet_frequency']} betting, {r['shown_hands']}":
                round(r["model_spread_p_lose"], 3) for r in results["e4"]
        },
    }
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"done in {metrics['runtime_s']}s -> {out}")


if __name__ == "__main__":
    main()
