"""Clean participant data, fit and compare the models, test the contrasts, make figures.

Usage:
  python scripts/analyze.py                              # data/raw -> results/human
  python scripts/analyze.py --data data/sim/full --out results/sim/full
  python scripts/analyze.py --launch 2026-12-09T00:00:00  # also drop files started before launch

Writes to the output folder: report.json (cleaning and headline numbers),
participants.csv, model_comparison.csv, param_sweep.csv, contrasts.csv,
condition_means.csv, and figures/. Trial-level data (one row per hand) goes
to <out>/trials.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from bluff.analysis import PARAM_GRID, adjusted_contrasts, compare_models, condition_means, contrasts  # noqa: E402
from bluff.data import clean, load_sessions  # noqa: E402
from bluff.predict import add_predictions  # noqa: E402
from run_simulations import GRID_INK, INK_2, SERIES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LABEL = {"full": "full Bayesian", "forgetting": "forgetting", "heuristic": "frequency heuristic", "fixed": "fixed style"}
COLOR = {"full": SERIES[0], "fixed": SERIES[1], "heuristic": SERIES[2], "forgetting": SERIES[3]}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID_INK, "legend.frameon": False, "figure.dpi": 150})


def plot_conditions(cm, path):
    cm = cm.sort_values(["opponent", "test_actions", "n_hands"])
    labels = [f"{r.opponent} · {r.n_hands}\n{'bet' if r.test_actions == 'bet-bet' else 'check'}"
              for r in cm.itertuples()]
    x = np.arange(len(cm))
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.4))
    for ax, (hcol, mcol, title) in zip(axes, [("human_p_win", "p_win", "How likely you win (rating, 0-1)"),
                                              ("human_p_bluff", "bluff", "Opponent's bluffing tendency (rating, 0-1)")]):
        for j, m in enumerate(["full", "forgetting", "heuristic", "fixed"]):
            ax.plot(x + (j - 1.5) * 0.12, cm[f"{m}_{mcol}"], "o", ms=6, color=COLOR[m], label=LABEL[m],
                    markeredgecolor="white", markeredgewidth=1)
        ax.errorbar(x, cm[hcol], yerr=cm[hcol + "_sem"], fmt="s", ms=7, color="#0b0b0b", ecolor="#0b0b0b",
                    capsize=0, label="people (mean ± SEM)", zorder=5)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(title, loc="left", fontsize=10)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, 0.95))
    fig.suptitle("Part 2: people's answers per condition, next to each model's prediction for the same hands. "
                 "x-axis: opponent · hands of history, and the opponent's round-2 action (bet or check).",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(best, path):
    null = best[best.model.str.startswith("null")].iloc[0]
    models = best[~best.model.str.startswith("null")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    for ax, col, title in zip(axes, ["win", "bluff", "choice"], ["Win ratings", "Bluff ratings", "Call/bet choices"]):
        vals = models[col] - null[col]
        colors = [COLOR[m] for m in models.model]
        ax.barh([LABEL[m] for m in models.model], vals, color=colors, height=0.55)
        ax.axvline(0, color=INK_2, lw=1)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("cross-validated log-likelihood\nabove the null model")
        ax.invert_yaxis() if ax is axes[0] else None
    fig.suptitle("Model comparison (leave-one-participant-out; higher is better)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_params(sweep, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, m, xlabel in zip(axes, ["full", "heuristic", "forgetting"],
                             ["prior concentration κ (baseline 7)", "prior concentration κ (baseline 7)",
                              "forgetting λ (baseline 0.8)"]):
        d = sweep[sweep.model == m].sort_values("param")
        ax.plot(d.param, d.fit_criterion, "o-", color=COLOR[m], lw=2)
        best = d.loc[d.fit_criterion.idxmax()]
        ax.plot([best.param], [best.fit_criterion], "o", ms=10, mfc="none", mec="#0b0b0b")
        if m != "forgetting":
            ax.set_xscale("log")
        ax.set_title(LABEL[m], loc="left", fontsize=10)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("CV log-likelihood\n(win ratings + choices)")
    fig.suptitle("Fitted parameters (circled: best). For H2, a best κ below 7 means people update more than "
                 "the baseline model.", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "results" / "human"))
    ap.add_argument("--launch", default=None, help="ISO time; files started earlier are treated as tests")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    people, trials, report = clean(load_sessions(Path(args.data)), args.launch)
    print(json.dumps(report, indent=1))
    if trials.empty:
        print("no analyzable participants")
        return
    people.drop(columns=["strategy", "confusing"]).to_csv(out / "participants.csv", index=False)

    best, sweep = compare_models(trials)
    best.to_csv(out / "model_comparison.csv", index=False)
    sweep.to_csv(out / "param_sweep.csv", index=False)

    params = {r.model: r.param for r in best.itertuples() if not r.model.startswith("null")}
    for m, p in params.items():
        trials = add_predictions(trials, m, p if m != "fixed" else 0.0, prefix=m)
    trials = add_predictions(trials, "full", 7.0, prefix="full_baseline")
    model_cols = {"full": "full", "forgetting": "forgetting", "heuristic": "heuristic", "fixed": "fixed"}
    trials.to_csv(out / "trials.csv", index=False)

    con = contrasts(trials, model_cols)
    con.to_csv(out / "contrasts.csv", index=False)
    # Key test on strength-adjusted win ratings, with two robustness checks: without the
    # earliest sessions (started before 2026-12-02 05:00 UTC, possibly team members using the
    # plain link) and without anyone whose median decision took under 5 seconds.
    robust = {
        "without sessions before 2026-12-02 05:00 UTC": list(people[people.started_at < "2026-12-02T05:00"].participant_id),
        "without median decision < 5 s": list(people[people.median_decision_s < 5].participant_id),
    }
    adj = adjusted_contrasts(trials, robust)
    adj.to_csv(out / "adjusted_contrasts.csv", index=False)
    cm = condition_means(trials, model_cols)
    cm.to_csv(out / "condition_means.csv", index=False)

    plot_conditions(cm, out / "figures" / "fig_condition_means.png")
    plot_comparison(best, out / "figures" / "fig_model_comparison.png")
    plot_params(sweep, out / "figures" / "fig_param_fits.png")

    report["model_ranking"] = [
        {"model": r.model, "param": None if np.isnan(r.param) else r.param,
         "cv_loglik_win": round(r.win, 1), "cv_loglik_bluff": round(r.bluff, 1), "cv_loglik_choice": round(r.choice, 1),
         "r_win": None if np.isnan(r.r_win) else round(r.r_win, 3)} for r in best.itertuples()]
    report["best_full_kappa"] = params.get("full")
    report["best_forgetting_lam"] = params.get("forgetting")
    report["param_grid"] = PARAM_GRID
    report["contrasts"] = con.round(4).to_dict(orient="records")
    report["adjusted_contrasts"] = adj.round(4).to_dict(orient="records")
    with open(out / "report.json", "w") as f:
        json.dump(report, f, indent=1, default=float)

    print("\nModel comparison (cross-validated log-likelihood, higher is better):")
    print(best[["model", "param_name", "param", "win", "bluff", "choice", "fit_criterion", "r_win"]].round(2).to_string(index=False))
    print("\nContrasts (people; and each model's predicted difference):")
    cols = ["contrast", "human_n", "human_diff", "human_p", "full_diff", "heuristic_diff", "fixed_diff"]
    print(con[[c for c in cols if c in con]].round(3).to_string(index=False))
    print("\nKey test, win ratings adjusted for hand strength (rating points):")
    print(adj[["sample", "contrast", "n", "mean_points", "p", "cohens_dz"]].round(3).to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
