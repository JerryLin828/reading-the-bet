"""Extra robustness checks on the human data (beyond scripts/analyze.py). Usage: <repo>/.venv/bin/python paper/robustness_checks.py <repo>  (needs statsmodels)"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, sys.argv[1] + "/src")
from bluff.analysis import _cv, _features, _logit  # noqa: E402
from bluff.predict import add_predictions  # noqa: E402

t = pd.read_csv(sys.argv[1] + "/results/human/trials.csv")
rng = np.random.default_rng(0)
print("trials", len(t), "people", t.participant_id.nunique())

# 1. per-participant CV log-lik difference, full (k=7) vs fixed, and bootstrap over people
def cv_ll(model, param, ycol, xcol, kind):
    df = _features(add_predictions(t, model, param, prefix="m"), "m")
    return pd.Series(_cv(df, xcol, ycol, kind), index=df.index)

res = {}
for name, (m, p) in {"full": ("full", 7.0), "forget": ("forgetting", 0.9), "fixed": ("fixed", 0.0)}.items():
    res[name] = {
        "win": cv_ll(m, p, "win_rating", "x_win", "linear"),
        "bluff": cv_ll(m, p, "bluff_rating", "x_bluff", "linear"),
        "choice": cv_ll(m, p, "y_aggr", "x_dev", "logistic"),
    }
for resp in ("win", "bluff", "choice"):
    d = (res["full"][resp] - res["fixed"][resp]).groupby(t.participant_id).sum()
    boots = [d.sample(len(d), replace=True, random_state=int(rng.integers(1e9))).sum() for _ in range(5000)]
    print(f"full-fixed {resp}: total {d.sum():.1f}, 95% boot CI [{np.percentile(boots,2.5):.1f}, {np.percentile(boots,97.5):.1f}],"
          f" people favoring full {int((d>0).sum())}/{len(d)}, sign p={stats.binomtest(int((d>0).sum()), len(d)).pvalue:.3f}")
    d2 = (res["full"][resp] - res["forget"][resp]).groupby(t.participant_id).sum()
    boots = [d2.sample(len(d2), replace=True, random_state=int(rng.integers(1e9))).sum() for _ in range(5000)]
    print(f"   full-forget {resp}: total {d2.sum():.1f}, CI [{np.percentile(boots,2.5):.1f}, {np.percentile(boots,97.5):.1f}]")

# 2. nested regression: does full's P(win) add to fixed's? cluster-robust by participant
import statsmodels.formula.api as smf  # noqa: E402
df = t.assign(lfix=_logit(t.fixed_p_win), lfull=_logit(t.full_p_win))
for f in ["win_rating ~ lfix", "win_rating ~ lfix + lfull"]:
    r = smf.ols(f, df).fit(cov_type="cluster", cov_kwds={"groups": df.participant_id.astype("category").cat.codes})
    print(f, "R2=%.3f" % r.rsquared, r.params.round(3).to_dict(), "p=", r.pvalues.round(4).to_dict())
r = smf.mixedlm("win_rating ~ lfix + lfull", df, groups=df.participant_id).fit()
print("mixed:", r.params.round(3).to_dict(), r.pvalues.round(4).to_dict())
p2 = df[df.part == 2]
r = smf.ols("win_rating ~ lfix + lfull", p2).fit(cov_type="cluster", cov_kwds={"groups": p2.participant_id.astype("category").cat.codes})
print("part2 only:", r.params.round(3).to_dict(), r.pvalues.round(4).to_dict())

# 3. alternative strength adjustments for the A-B contrasts
def contrasts_from(resid):
    q = df.assign(r=resid)
    q = q[q.part == 2]
    g = q.groupby(["participant_id", "opponent", "test_actions"]).r.mean().unstack(["opponent", "test_actions"])
    bet = g[("A", "bet-bet")] - g[("B", "bet-bet")]
    chk = g[("A", "bet-check")] - g[("B", "bet-check")]
    out = {}
    for k, s in {"bet": bet, "check": chk, "inter": chk - bet}.items():
        s = s.dropna()
        out[k] = f"{s.mean():+.2f} (p={stats.ttest_1samp(s,0).pvalue:.3f})"
    return out

adj = {
    "none (raw)": df.win_rating,
    "logit linear (repo)": smf.ols("win_rating ~ lfix", df).fit().resid,
    "prob linear": smf.ols("win_rating ~ fixed_p_win", df).fit().resid,
    "cubic logit": smf.ols("win_rating ~ lfix + I(lfix**2) + I(lfix**3)", df).fit().resid,
    "cubic + action + hand kind": smf.ols("win_rating ~ lfix + I(lfix**2) + I(lfix**3) + C(test_actions) + C(hand_kind)", df).fit().resid,
    "per-person slope": smf.ols("win_rating ~ C(participant_id)*lfix", df).fit().resid,
}
for k, v in adj.items():
    print(f"{k:30s}", contrasts_from(v))
# the same contrasts in the model's predictions (rating scale via repo link fit to people)
for m in ["full_p_win", "fixed_p_win"]:
    lm = _logit(df[m])
    print(m, "predicted (prob scale)", contrasts_from(df[m]))

# 4. condition-level correlations (Part 2: 12 cells; Part 1: 4 cells)
keys2 = ["opponent", "test_actions", "n_hands"]
for part, keys in [(2, keys2), (1, ["cover_story", "test_actions"])]:
    q = df[df.part == part]
    cm = q.groupby(keys)[["p_win", "p_bluff", "full_p_win", "fixed_p_win", "heuristic_p_win", "forgetting_p_win",
                          "full_bluff", "fixed_bluff", "heuristic_bluff", "forgetting_bluff"]].mean()
    for m in ["full", "forgetting", "heuristic", "fixed"]:
        rw = np.corrcoef(cm.p_win, cm[f"{m}_p_win"])[0, 1]
        rb = np.corrcoef(cm.p_bluff, cm[f"{m}_bluff"])[0, 1] if cm[f"{m}_bluff"].std() > 1e-9 else np.nan
        print(f"part{part} {m:10s} r_win={rw:.3f} r_bluff={rb:.3f}")

# 5. choices
p2 = df[df.part == 2]
print("call/bet rate by opponent x action:\n", p2.groupby(["opponent", "test_actions"]).aggressive.mean().round(2))
best = (df.full_dev > 0).astype(int)
print("agreement with full-Bayes best action: %.2f; with fixed: %.2f" % ((best == df.aggressive).mean(),
      ((df.fixed_dev > 0).astype(int) == df.aggressive).mean()))
print("mean chips per hand:", df.chips.mean().round(2))
# 6. H2 pieces: bluff rating gap by history length vs model
for n in (4, 12):
    q = p2[p2.n_hands == n]
    print(n, q.groupby("opponent")[["p_bluff", "full_bluff"]].mean().round(2).to_dict())
