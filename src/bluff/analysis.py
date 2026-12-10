"""Fit the observer models to participants' responses and compare them.

Three responses per scored hand, each with its own link from model to data:
  win rating (1-10)    rating = a + b * logit(model p_win) + Gaussian noise
  bluff rating (1-10)  rating = a + b * (model bluff estimate) + Gaussian noise
  choice               P(call or bet) = sigmoid(c + beta * (model EV difference))
Links are refit for every model, so models are compared on how well their
*ordering and spacing* of hands matches people, not on the raw scale.

Model comparison uses leave-one-participant-out cross-validation: fit the link
on everyone else, score the held-out person's responses (log-likelihood).
Each model's own parameter (prior concentration kappa, or forgetting lam) is
chosen on a grid by the summed cross-validated log-likelihood of win ratings
and choices. A "null" model (intercept only) is the floor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

from .predict import MODEL_NAMES, add_predictions

PARAM_GRID = {
    "full": [1.0, 2.0, 3.5, 7.0, 14.0, 28.0],
    "heuristic": [1.0, 2.0, 3.5, 7.0, 14.0, 28.0],
    "forgetting": [0.0, 0.25, 0.5, 0.75, 0.9, 1.0],
    "fixed": [0.0],
}
PARAM_NAME = {"full": "kappa", "heuristic": "kappa", "forgetting": "lam", "fixed": "-"}


def _logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


# --- links ------------------------------------------------------------------------

def _fit_linear(x, y):
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    sigma = max(float(np.sqrt(np.mean(resid ** 2))), 1e-3)
    return coef, sigma


def _ll_linear(coef, sigma, x, y):
    pred = coef[0] + coef[1] * x
    return stats.norm.logpdf(y, pred, sigma)


def _fit_logistic(x, y):
    def nll(w):
        z = w[0] + w[1] * x
        return -np.sum(y * z - np.logaddexp(0, z))
    return minimize(nll, np.zeros(2), method="L-BFGS-B", bounds=[(-10, 10), (-10, 10)]).x


def _ll_logistic(w, x, y):
    z = w[0] + w[1] * x
    return y * z - np.logaddexp(0, z)


def _cv(df, x_col, y_col, kind):
    """Leave-one-participant-out log-likelihood per trial (array aligned with df)."""
    ll = np.empty(len(df))
    x_all = df[x_col].to_numpy(float) if x_col else np.zeros(len(df))
    y_all = df[y_col].to_numpy(float)
    for pid in df.participant_id.unique():
        test = (df.participant_id == pid).to_numpy()
        x, y = x_all[~test], y_all[~test]
        if kind == "linear":
            coef, sigma = _fit_linear(x, y)
            ll[test] = _ll_linear(coef, sigma, x_all[test], y_all[test])
        else:
            w = _fit_logistic(x, y)
            ll[test] = _ll_logistic(w, x_all[test], y_all[test])
    return ll


def _features(df, prefix):
    out = df.copy()
    out["x_win"] = _logit(out[f"{prefix}_p_win"])
    out["x_bluff"] = out[f"{prefix}_bluff"]
    out["x_dev"] = out[f"{prefix}_dev"]
    out["y_aggr"] = out.aggressive.astype(float)
    return out


def score_model(trials, model, param):
    df = _features(add_predictions(trials, model, param, prefix="m"), "m")
    return {
        "win": _cv(df, "x_win", "win_rating", "linear").sum(),
        "bluff": _cv(df, "x_bluff", "bluff_rating", "linear").sum(),
        "choice": _cv(df, "x_dev", "y_aggr", "logistic").sum(),
        "r_win": float(np.corrcoef(df.x_win, df.win_rating)[0, 1]) if df.x_win.std() > 0 else np.nan,
        "r_bluff": float(np.corrcoef(df.x_bluff, df.bluff_rating)[0, 1]) if df.x_bluff.std() > 0 else np.nan,
    }


def score_null(trials):
    df = trials.assign(zero=0.0, y_aggr=trials.aggressive.astype(float))
    return {
        "win": _cv(df, "zero", "win_rating", "linear").sum(),
        "bluff": _cv(df, "zero", "bluff_rating", "linear").sum(),
        "choice": _cv(df, "zero", "y_aggr", "logistic").sum(),
        "r_win": np.nan, "r_bluff": np.nan,
    }


def compare_models(trials) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (comparison table at each model's best parameter, full parameter sweep)."""
    sweep = []
    for model in MODEL_NAMES:
        for param in PARAM_GRID[model]:
            s = score_model(trials, model, param)
            sweep.append({"model": model, "param_name": PARAM_NAME[model], "param": param, **s,
                          "fit_criterion": s["win"] + s["choice"]})
    sweep = pd.DataFrame(sweep)
    best = sweep.loc[sweep.groupby("model").fit_criterion.idxmax()].copy()
    null = score_null(trials)
    best = pd.concat([best, pd.DataFrame([{"model": "null (intercept only)", "param_name": "-", "param": np.nan,
                                           **null, "fit_criterion": null["win"] + null["choice"]}])])
    n = len(trials)
    for col in ("win", "bluff", "choice"):
        best[f"{col}_per_trial"] = best[col] / n
    best = best.sort_values("fit_criterion", ascending=False).reset_index(drop=True)
    return best, sweep


# --- contrasts ------------------------------------------------------------------------

def _paired(a: pd.Series, b: pd.Series) -> dict:
    d = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    if len(d) < 2:
        return {"n": len(d), "mean_a": np.nan, "mean_b": np.nan, "diff": np.nan, "t": np.nan, "p": np.nan,
                "p_wilcoxon": np.nan, "cohens_dz": np.nan}
    t, p = stats.ttest_rel(d.a, d.b)
    diff = d.a - d.b
    try:
        pw = stats.wilcoxon(d.a, d.b).pvalue
    except ValueError:
        pw = np.nan
    return {"n": len(d), "mean_a": d.a.mean(), "mean_b": d.b.mean(), "diff": diff.mean(), "t": t, "p": p,
            "p_wilcoxon": pw, "cohens_dz": diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else np.nan}


def contrasts(trials, model_cols: dict[str, str]) -> pd.DataFrame:
    """Within-participant contrasts on people's answers, with each model's prediction for the same trials.

    model_cols maps a label to a column prefix already added with add_predictions.
    """
    rows = []
    p2 = trials[trials.part == 2]
    p1 = trials[trials.part == 1]

    def per_person(df, by, col):
        return df.groupby(["participant_id", by])[col].mean().unstack(by)

    specs = [
        ("P(win) rating, opponent A vs B (Part 2)", p2, "opponent", "p_win", "A", "B", "p_win"),
        ("P(win) rating, opponent A vs C (Part 2)", p2, "opponent", "p_win", "A", "C", "p_win"),
        ("Bluff rating, opponent B vs A (Part 2)", p2, "opponent", "p_bluff", "B", "A", "bluff"),
        ("Bluff rating, opponent C vs A (Part 2)", p2, "opponent", "p_bluff", "C", "A", "bluff"),
        ("Call/bet rate, opponent B vs A (Part 2)", p2, "opponent", "aggressive", "B", "A", None),
        ("Bluff rating, 'bluffs a lot' vs none (Part 1)", p1, "cover_story", "p_bluff", "bluffs a lot", "none", "bluff"),
        ("P(win) rating, 'bluffs a lot' vs none (Part 1)", p1, "cover_story", "p_win", "bluffs a lot", "none", "p_win"),
    ]
    for label, df, by, col, a, b, mcol in specs:
        if df.empty or by not in df:
            continue
        human = per_person(df, by, col)
        if a not in human or b not in human:
            continue
        row = {"contrast": label, **{f"human_{k}": v for k, v in _paired(human[a], human[b]).items()}}
        if mcol:
            for name, prefix in model_cols.items():
                m = per_person(df, by, f"{prefix}_{mcol}")
                row[f"{name}_diff"] = float((m[a] - m[b]).mean())
        rows.append(row)

    # B's check should read as strength, A's check as weakness (full Bayesian); test the interaction.
    bc = p2[p2.opponent.isin(["A", "B"])]
    if not bc.empty:
        g = bc.groupby(["participant_id", "opponent", "test_actions"]).p_win.mean().unstack(["opponent", "test_actions"])
        need = [("A", "bet-check"), ("B", "bet-check"), ("A", "bet-bet"), ("B", "bet-bet")]
        if all(k in g for k in need):
            check_gap = g[("A", "bet-check")] - g[("B", "bet-check")]
            bet_gap = g[("A", "bet-bet")] - g[("B", "bet-bet")]
            row = {"contrast": "P(win): (A-B after a check) vs (A-B after a bet)",
                   **{f"human_{k}": v for k, v in _paired(check_gap, bet_gap).items()}}
            for name, prefix in model_cols.items():
                gm = bc.groupby(["participant_id", "opponent", "test_actions"])[f"{prefix}_p_win"].mean().unstack(["opponent", "test_actions"])
                row[f"{name}_diff"] = float(((gm[("A", "bet-check")] - gm[("B", "bet-check")])
                                             - (gm[("A", "bet-bet")] - gm[("B", "bet-bet")])).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def condition_means(trials, model_cols: dict[str, str]) -> pd.DataFrame:
    """People's mean answers per Part 2 condition, next to each model's mean prediction."""
    p2 = trials[trials.part == 2]
    keys = ["opponent", "test_actions", "n_hands"]
    agg = {"p_win": ["mean", "sem"], "p_bluff": ["mean", "sem"], "aggressive": "mean", "participant_id": "nunique"}
    out = p2.groupby(keys).agg(agg)
    out.columns = ["human_p_win", "human_p_win_sem", "human_p_bluff", "human_p_bluff_sem", "human_aggressive", "n"]
    for name, prefix in model_cols.items():
        out[f"{name}_p_win"] = p2.groupby(keys)[f"{prefix}_p_win"].mean()
        out[f"{name}_bluff"] = p2.groupby(keys)[f"{prefix}_bluff"].mean()
    return out.reset_index()


# --- the key test: opponent effects beyond hand strength ------------------------------

def strength_adjusted(trials) -> pd.DataFrame:
    """Win ratings with the effect of the participant's own cards removed.

    The fixed-style model knows the cards but nothing about any opponent, so
    its prediction captures pure hand strength. Fitting win_rating to it
    (rating = a + b * logit(fixed p_win)) and keeping the residual leaves the
    part of each answer that depends on who the opponent is. Different
    opponents' test hands are not identical, so raw rating differences between
    opponents partly reflect the cards; these residuals do not.
    """
    df = trials.copy()
    x = _logit(df.fixed_p_win)
    coef, _ = _fit_linear(x.to_numpy(), df.win_rating.to_numpy(float))
    df["resid_win"] = df.win_rating - (coef[0] + coef[1] * x)
    return df


def adjusted_contrasts(trials, drop: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """A vs B after a bet, after a check, and their interaction, on strength-adjusted win
    ratings (rating points), plus the B - A bluff-rating gap. `drop` maps a robustness-check
    label to participant ids to leave out."""
    rows = []
    sets = {"all participants": []}
    sets.update(drop or {})
    for label, ids in sets.items():
        p2 = strength_adjusted(trials[~trials.participant_id.isin(ids)])
        p2 = p2[p2.part == 2]
        g = p2.groupby(["participant_id", "opponent", "test_actions"]).resid_win.mean().unstack(["opponent", "test_actions"])
        after_bet = g[("A", "bet-bet")] - g[("B", "bet-bet")]
        after_check = g[("A", "bet-check")] - g[("B", "bet-check")]
        bl = p2.groupby(["participant_id", "opponent"]).bluff_rating.mean().unstack()
        for name, series in [("win rating A - B after a bet", after_bet),
                             ("win rating A - B after a check", after_check),
                             ("interaction: (A - B after check) - (A - B after bet)", after_check - after_bet),
                             ("bluff rating B - A", bl.B - bl.A),
                             ("bluff rating C - A", bl.C - bl.A)]:
            s = series.dropna()
            t, p = stats.ttest_1samp(s, 0)
            rows.append({"sample": label, "contrast": name, "n": len(s), "mean_points": s.mean(),
                         "sd": s.std(ddof=1), "t": t, "p": p, "cohens_dz": s.mean() / s.std(ddof=1)})
    return pd.DataFrame(rows)
