"""Extended analyses for the paper (beyond the repo's scripts/analyze.py).

    <repo>/.venv/bin/python paper/extended_analyses.py <repo>

Writes figures to paper/figures/, LaTeX snippets to paper/generated/, and
prints every number quoted in the paper. Needs statsmodels.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO / "src"))
from bluff.analysis import _cv, _fit_linear, _ll_linear, _fit_logistic, _ll_logistic, _logit  # noqa: E402
from bluff.inference import GRID, infer_from_log_theta  # noqa: E402
from bluff.models import CardBlind, FullBayes  # noqa: E402
from bluff.predict import add_predictions, load_scenarios, prior  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
GEN = HERE / "generated"
FIG.mkdir(exist_ok=True)
GEN.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRIDC,
    "grid.linewidth": 0.5, "lines.linewidth": 1.6, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
rng = np.random.default_rng(0)


def boot_ci(per_person: pd.Series, n=5000):
    v = per_person.to_numpy()
    b = [rng.choice(v, len(v)).sum() for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def section(t):
    print("\n" + "=" * 8, t, "=" * 8)


t = pd.read_csv(REPO / "results/human/trials.csv")
stim = {v: {s["id"]: s for s in json.loads((REPO / f"stimuli/version_{v}.json").read_text())["scenarios"]}
        for v in (0, 1)}


def scen(row):
    return stim[int(row.version)][row.scenario_id]


t["own_strength"] = [scen(r)["test"]["own_strength"] for r in t.itertuples()]
t["ideal_chips"] = [scen(r)["benchmarks"]["ideal_chips"] for r in t.itertuples()]
t["hindsight_chips"] = [scen(r)["benchmarks"]["hindsight_chips"] for r in t.itertuples()]
t["ideal_choice"] = [scen(r)["benchmarks"]["ideal_choice"] for r in t.itertuples()]


# history summaries as a person would read them: a shown hand is weak if its displayed (final) strength < 1/3
def hist_stats(s):
    h = s["history"]
    if not h:
        return dict(n=0, emp_b=np.nan, emp_share=np.nan, bet_rate=np.nan)
    weak = np.array([x["opponent_strength"] < 1 / 3 for x in h])
    bet = np.array(["bet" in x["opponent_actions"] for x in h])
    return dict(n=len(h),
                emp_b=((bet & weak).sum() + 0.5) / (weak.sum() + 1),        # P(bet | weak), smoothed
                emp_share=((bet & weak).sum() + 0.5) / (bet.sum() + 1),     # P(weak | bet): share of bets that were bluffs
                bet_rate=bet.mean())


hs = pd.DataFrame([hist_stats(scen(r)) for r in t.itertuples()], index=t.index)
t = pd.concat([t, hs], axis=1)
p2 = t[t.part == 2].copy()

# =============================================================== 1. posterior heatmaps
section("posterior over (b, v) after the 12-hand histories, version 0")
sc0 = load_scenarios(0)
ids = {o: next(s["id"] for s in stim[0].values() if s["part"] == 2 and s["condition"]["opponent"] == o
               and s["condition"]["n_hands"] == 12) for o in "ABC"}
fig, axes = plt.subplots(2, 3, figsize=(3.3, 2.45), sharex=True, sharey=True)
for col, o in enumerate("ABC"):
    hist = list(sc0[ids[o]].history)
    for row, (m, lab) in enumerate([(FullBayes(prior(7.0, False)), "Full Bayesian"),
                                     (CardBlind(prior(7.0, False)), "Freq. heuristic")]):
        post = infer_from_log_theta(m.log_theta(hist), None)
        ax = axes[row, col]
        ax.imshow(post.joint_theta.T, origin="lower", extent=(0, 1, 0, 1), cmap="Blues", aspect="auto")
        ax.plot(post.b_mean, post.v_mean, "o", ms=3.5, color=ORANGE, mec="white", mew=0.5)
        ax.grid(False)
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        if row == 0:
            ax.set_title(f"Opponent {o}")
        if col == 0:
            ax.set_ylabel(f"{lab}\n$v$ = P(bet | strong)", fontsize=7)
        if row == 1:
            ax.set_xlabel("$b$ = P(bet | weak)", fontsize=7)
        print(f"{o} {lab:16s} E[b]={post.b_mean:.2f} E[v]={post.v_mean:.2f}")
fig.tight_layout(h_pad=0.3, w_pad=0.3)
fig.savefig(FIG / "fig_posteriors.pdf")
plt.close(fig)

# =============================================================== 2. example history table
SUIT = {"s": r"$\spadesuit$", "h": r"\textcolor{red}{$\heartsuit$}", "d": r"\textcolor{red}{$\diamondsuit$}",
        "c": r"$\clubsuit$"}


def card(c):
    r = {"T": "10"}.get(c[0], c[0])
    return f"{r}{SUIT[c[1]]}"


def hist_table(o):
    s = next(s for s in stim[0].values() if s["part"] == 2 and s["condition"]["opponent"] == o
             and s["condition"]["n_hands"] == 4)
    rows = []
    for i, h in enumerate(s["history"], 1):
        acts = ", ".join(a for a in h["opponent_actions"])
        rows.append(f"{o}{i} & {card(h['opponent_cards'][0])} {card(h['opponent_cards'][1])} & {card(h['shared'])} & "
                    f"{h['opponent_hand']} & {100 * h['opponent_strength']:.0f}\\% & {acts} \\\\")
    return rows, s


lines = [r"\begin{tabular}{@{}llllrl@{}}", r"\toprule",
         r"& Opp.\ cards & Shared & Hand & Beats & Opp.\ actions \\", r"\midrule"]
for o in "ABC":
    rows, s = hist_table(o)
    lines += rows
    if o != "C":
        lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}"]
(GEN / "example_histories.tex").write_text("\n".join(lines) + "\n")
print("wrote example_histories.tex")

# =============================================================== 3. readings of the bluff question
section("what does the bluff rating track? (Part 2, 152 trials)")
p2 = add_predictions(p2, "full", 7.0, prefix="k7")
p2 = add_predictions(p2, "full", 2.0, prefix="k2")


def cv_linear_multi(df, xcols, ycol):
    ll = np.empty(len(df))
    X_all = np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in xcols])
    y_all = df[ycol].to_numpy(float)
    for pid in df.participant_id.unique():
        te = (df.participant_id == pid).to_numpy()
        coef, *_ = np.linalg.lstsq(X_all[~te], y_all[~te], rcond=None)
        sig = np.sqrt(np.mean((y_all[~te] - X_all[~te] @ coef) ** 2))
        ll[te] = stats.norm.logpdf(y_all[te], X_all[te] @ coef, sig)
    return pd.Series(ll, index=df.index)


bluff_preds = {
    "intercept only": [],
    "betting rate (all 0.5)": ["bet_rate"],
    "frequency heuristic E[b]": ["heuristic_bluff"],
    "full Bayesian E[b], kappa=7": ["k7_bluff"],
    "full Bayesian E[b], kappa=2": ["k2_bluff"],
    "observed P(bet | weak)": ["emp_b"],
    "observed P(weak | bet)": ["emp_share"],
    "P(bet|weak) + P(weak|bet)": ["emp_b", "emp_share"],
}
bl = {k: cv_linear_multi(p2, v, "bluff_rating") for k, v in bluff_preds.items()}
base = bl["full Bayesian E[b], kappa=7"]
rows = []
for k, ll in bl.items():
    d = (ll - base).groupby(p2.participant_id).sum()
    lo, hi = boot_ci(d)
    r = np.corrcoef(p2[bluff_preds[k][0]], p2.bluff_rating)[0, 1] if bluff_preds[k] and p2[bluff_preds[k][0]].std() > 0 else np.nan
    rows.append(dict(predictor=k, cv_ll=ll.sum(), vs_full7=d.sum(), lo=lo, hi=hi, r=r))
bluff_tab = pd.DataFrame(rows)
print(bluff_tab.round(2).to_string(index=False))
import statsmodels.formula.api as smf  # noqa: E402
cl = {"cov_type": "cluster", "cov_kwds": {"groups": p2.participant_id.astype("category").cat.codes}}
r2 = smf.ols("bluff_rating ~ emp_b + emp_share", p2).fit(**cl)
print("both empirical predictors:", r2.params.round(2).to_dict(), r2.pvalues.round(4).to_dict())
cond_means = p2.groupby(["opponent", "n_hands"])[["p_bluff", "k7_bluff", "emp_b", "emp_share"]].mean().round(2)
print(cond_means)

# =============================================================== 4. anchoring on own displayed strength
section("win ratings: anchoring on own displayed hand strength (all 228 trials)")
t = add_predictions(t, "full", 7.0, prefix="k7")
t["l_full"] = _logit(t.k7_p_win)
t["l_fixed"] = _logit(t.fixed_p_win)
t["l_own"] = _logit(t.own_strength)
win_preds = {"intercept only": [], "own displayed strength": ["l_own"], "fixed style": ["l_fixed"],
             "full Bayesian": ["l_full"], "full Bayesian + own strength": ["l_full", "l_own"]}
wl = {k: cv_linear_multi(t, v, "win_rating") for k, v in win_preds.items()}
rows = []
for k, ll in wl.items():
    d = (ll - wl["full Bayesian"]).groupby(t.participant_id).sum()
    lo, hi = boot_ci(d)
    rows.append(dict(predictor=k, cv_ll=ll.sum(), vs_full=d.sum(), lo=lo, hi=hi))
win_tab = pd.DataFrame(rows)
print(win_tab.round(2).to_string(index=False))
cl_t = {"cov_type": "cluster", "cov_kwds": {"groups": t.participant_id.astype("category").cat.codes}}
ra = smf.ols("win_rating ~ l_full + l_own", t).fit(**cl_t)
print("full + own:", ra.params.round(3).to_dict(), ra.pvalues.round(4).to_dict(), "R2", round(ra.rsquared, 3))
for f in ["win_rating ~ l_own", "win_rating ~ l_full"]:
    print(f, "R2", round(smf.ols(f, t).fit().rsquared, 3))
w_own = ra.params.l_own / (ra.params.l_own + ra.params.l_full)
print(f"relative weight on own strength: {w_own:.2f}")
# same for Part 2 only
ra2 = smf.ols("win_rating ~ l_full + l_own", t[t.part == 2]).fit(cov_type="cluster", cov_kwds={
    "groups": t[t.part == 2].participant_id.astype("category").cat.codes})
print("part 2 full + own:", ra2.params.round(3).to_dict(), ra2.pvalues.round(4).to_dict())
print("corr(own strength, fixed P(win)) =", round(np.corrcoef(t.l_own, t.l_fixed)[0, 1], 3),
      "corr(own, full) =", round(np.corrcoef(t.l_own, t.l_full)[0, 1], 3))

# =============================================================== 5. nested CV: shared vs response-specific kappa
section("nested leave-one-participant-out: one kappa for all responses vs one per response")
KAP = [1.0, 2.0, 3.5, 7.0, 14.0, 28.0]
feats = {}
for k in KAP:
    d = add_predictions(t, "full", k, prefix="m")
    feats[k] = dict(win=_logit(d.m_p_win).to_numpy(), bluff=d.m_bluff.to_numpy(), choice=d.m_dev.to_numpy())
Y = dict(win=t.win_rating.to_numpy(float), bluff=t.bluff_rating.to_numpy(float), choice=t.aggressive.to_numpy(float))
pids = t.participant_id.to_numpy()


def fit_score(resp, x_tr, y_tr, x_te, y_te):
    if resp == "choice":
        w = _fit_logistic(x_tr, y_tr)
        return _ll_logistic(w, x_te, y_te)
    c, s = _fit_linear(x_tr, y_tr)
    return _ll_linear(c, s, x_te, y_te)


def inner_ll(resp, k, train_mask):
    """Within-training-set LOPO log-lik for one response and kappa (used to pick kappa)."""
    tot = 0.0
    tp = np.unique(pids[train_mask])
    for q in tp:
        te = train_mask & (pids == q)
        tr = train_mask & (pids != q)
        tot += fit_score(resp, feats[k][resp][tr], Y[resp][tr], feats[k][resp][te], Y[resp][te]).sum()
    return tot


res = {"shared": {r: np.zeros(len(t)) for r in Y}, "specific": {r: np.zeros(len(t)) for r in Y}}
chosen = {"shared": [], "specific": []}
for p in np.unique(pids):
    te = pids == p
    tr = ~te
    inner = {(r, k): inner_ll(r, k, tr) for r in Y for k in KAP}
    k_sh = max(KAP, key=lambda k: sum(inner[(r, k)] for r in Y))
    k_sp = {r: max(KAP, key=lambda k: inner[(r, k)]) for r in Y}
    chosen["shared"].append(k_sh)
    chosen["specific"].append(k_sp)
    for r in Y:
        res["shared"][r][te] = fit_score(r, feats[k_sh][r][tr], Y[r][tr], feats[k_sh][r][te], Y[r][te])
        res["specific"][r][te] = fit_score(r, feats[k_sp[r]][r][tr], Y[r][tr], feats[k_sp[r]][r][te], Y[r][te])
print("kappa chosen (shared):", pd.Series(chosen["shared"]).value_counts().to_dict())
for r in Y:
    print(f"kappa chosen for {r}:", pd.Series([c[r] for c in chosen["specific"]]).value_counts().to_dict())
tot = {m: sum(res[m][r] for r in Y) for m in res}
for r in list(Y) + ["total"]:
    a = tot["specific"] if r == "total" else res["specific"][r]
    b = tot["shared"] if r == "total" else res["shared"][r]
    d = pd.Series(a - b).groupby(pids).sum()
    lo, hi = boot_ci(d)
    print(f"{r:7s} specific - shared = {d.sum():+.1f} [{lo:+.1f}, {hi:+.1f}], people favoring specific {(d > 0).sum()}/{len(d)}")

# =============================================================== 6. choices and earnings
section("choices and earnings")
t["ideal_aggr"] = t.ideal_choice.isin(["call", "bet"]).astype(int)
print("agreement with ideal (full Bayesian) choice: %.2f" % (t.aggressive == t.ideal_aggr).mean())
print("agreement with fixed-style best choice: %.2f" % (t.aggressive == (t.fixed_dev > 0)).mean())
print("agreement by part:", t.groupby("part").apply(lambda d: (d.aggressive == d.ideal_aggr).mean()).round(2).to_dict())
pp = t.groupby("participant_id")[["chips", "ideal_chips", "hindsight_chips"]].sum()
print("per-person total chips: mean %.1f (SD %.1f); ideal reader %.1f; hindsight %.1f" % (
    pp.chips.mean(), pp.chips.std(), pp.ideal_chips.mean(), pp.hindsight_chips.mean()))
print("people beating the ideal reader:", int((pp.chips > pp.ideal_chips).sum()), "/", len(pp))
d = t.full_dev
lw = smf.logit("y ~ full_dev", t.assign(y=t.aggressive.astype(int))).fit(disp=0)
print("logistic choice slope on full EV diff:", lw.params.round(3).to_dict())
for o in "ABC":
    for a in ["bet-bet", "bet-check"]:
        q = p2[(p2.opponent == o) & (p2.test_actions == a)]
        qq = t.loc[q.index]
        print(o, a, "aggr %.2f ideal %.2f" % (qq.aggressive.mean(), qq.ideal_aggr.mean()))

# choice-curve figure
fig, ax = plt.subplots(figsize=(3.3, 1.9))
bins = np.array([-12, -4, -2, -0.5, 0.5, 2, 4, 12])
for (dec, lab, col, mk) in [("call_fold", "facing a bet (call vs fold)", BLUE, "o"),
                            ("check_bet", "after a check (bet vs check)", ORANGE, "s")]:
    q = t[t.decision_type == dec]
    cut = pd.cut(q.full_dev, bins)
    g = q.groupby(cut, observed=True).agg(x=("full_dev", "mean"), y=("aggressive", "mean"), n=("aggressive", "size"))
    g = g[g.n >= 4]
    se = np.sqrt(g.y * (1 - g.y) / g.n)
    ax.errorbar(g.x, g.y, yerr=se, fmt=mk, color=col, ms=4, mec="white", mew=0.5, elinewidth=0.8, label=lab)
xs = np.linspace(-10, 10, 200)
ax.plot(xs, 1 / (1 + np.exp(-(lw.params.Intercept + lw.params.full_dev * xs))), color=INK2, lw=1, label="logistic fit")
ax.axvline(0, color=INK2, lw=0.5, ls=":")
ax.set_xlabel("full Bayesian EV(call or bet) $-$ EV(fold or check), chips")
ax.set_ylabel("P(call or bet)")
ax.set_ylim(-0.03, 1.03)
ax.legend(frameon=False, fontsize=6.3, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "fig_choices.pdf")
plt.close(fig)

# =============================================================== 7. individual differences
section("individual differences")
from bluff.analysis import strength_adjusted  # noqa: E402
adj = strength_adjusted(t)
a2 = adj[adj.part == 2]
g = a2.groupby(["participant_id", "opponent", "test_actions"]).resid_win.mean().unstack(["opponent", "test_actions"])
eff_bet = -(g[("A", "bet-bet")] - g[("B", "bet-bet")])            # positive = model direction
eff_chk = g[("A", "bet-check")] - g[("B", "bet-check")]
blf = p2.groupby(["participant_id", "opponent"]).bluff_rating.mean().unstack()
ind = pd.DataFrame({"win_effect_bet": eff_bet, "win_effect_check": eff_chk, "bluff_BA": blf.B - blf.A})
rt = p2.groupby("participant_id").agg(rt_hist=("rt_history_ms", "median"), rt_dec=("rt_decision_ms", "median"))
ind = ind.join(rt)
ind["rt_hist_s"] = ind.rt_hist / 1000
print("people with A-B effect in model direction: after bet %d/19, after check %d/19, bluff B>A %d/19" % (
    (ind.win_effect_bet > 0).sum(), (ind.win_effect_check > 0).sum(), (ind.bluff_BA > 0).sum()))
print("median history viewing time: %.1f s (IQR %.1f-%.1f)" % (ind.rt_hist_s.median(), *ind.rt_hist_s.quantile([.25, .75])))
for c in ["win_effect_bet", "bluff_BA"]:
    r, p = stats.spearmanr(ind.rt_hist_s, ind[c])
    print(f"spearman(history time, {c}) = {r:.2f}, p = {p:.3f}")
r, p = stats.spearmanr(ind.bluff_BA, ind.win_effect_bet)
print(f"spearman(bluff_BA, win_effect_bet) = {r:.2f}, p = {p:.3f}")
# per-person CV advantage of full over fixed on win ratings (repo link, LOPO)
d_full = _cv(t.assign(x=_logit(t.k7_p_win)), "x", "win_rating", "linear")
d_fix = _cv(t.assign(x=_logit(t.fixed_p_win)), "x", "win_rating", "linear")
ind["dLL_win"] = pd.Series(d_full - d_fix).groupby(t.participant_id.to_numpy()).sum()
r, p = stats.spearmanr(ind.rt_hist_s, ind.dLL_win)
print(f"spearman(history time, dLL win) = {r:.2f}, p = {p:.3f}")
exp = pd.read_csv(REPO / "results/human/participants.csv").set_index("participant_id").poker_experience
ind = ind.join(exp)
print(ind.groupby("poker_experience")[["win_effect_bet", "bluff_BA", "dLL_win"]].mean().round(2))

fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.75))
o = ind.sort_values("dLL_win")
axes[0].bar(np.arange(len(o)), o.dLL_win, color=[BLUE if v > 0 else ORANGE for v in o.dLL_win], width=0.75)
axes[0].axhline(0, color=INK2, lw=0.6)
axes[0].set_xticks([])
axes[0].set_xlabel("participants (sorted)")
axes[0].set_ylabel(r"$\Delta$ CV log-lik., win ratings" "\n(full $-$ fixed style)", fontsize=7)
axes[0].grid(axis="x", visible=False)
axes[1].scatter(ind.bluff_BA, ind.win_effect_bet, s=14, color=BLUE, edgecolor="white", lw=0.5)
axes[1].axhline(0, color=INK2, lw=0.5); axes[1].axvline(0, color=INK2, lw=0.5)
axes[1].set_xlabel("bluff rating B $-$ A (points)", fontsize=7)
axes[1].set_ylabel("adj. win rating B $-$ A\nafter a bet (points)", fontsize=7)
fig.tight_layout(w_pad=0.8)
fig.savefig(FIG / "fig_individual.pdf")
plt.close(fig)

# =============================================================== 8. learning by history length
section("bluff ratings by opponent and history length vs models")
lc = p2.groupby(["opponent", "n_hands"]).agg(h=("p_bluff", "mean"), se=("p_bluff", "sem"),
                                             k7=("k7_bluff", "mean"), k2=("k2_bluff", "mean"),
                                             heur=("heuristic_bluff", "mean")).reset_index()
print(lc.round(2).to_string(index=False))
fig, axes = plt.subplots(1, 3, figsize=(3.3, 1.65), sharey=True)
for ax, o in zip(axes, "ABC"):
    q = lc[lc.opponent == o]
    # model curves over 0..12 hands use the condition means at 4 and 12 plus the prior at 0
    ax.errorbar(q.n_hands, q.h, yerr=q.se, fmt="s-", color=INK, ms=4, lw=1, elinewidth=0.8, label="people")
    ax.plot([0] + list(q.n_hands), [2 / 7] + list(q.k7), "o--", color=BLUE, ms=3.5, lw=1.2, label=r"full, $\kappa$=7")
    ax.plot([0] + list(q.n_hands), [2 / 7] + list(q.k2), "^:", color=ORANGE, ms=3.5, lw=1.2, label=r"full, $\kappa$=2")
    es = p2[p2.opponent == o].groupby("n_hands").emp_share.mean()
    ax.plot(es.index, es.values, "D", ms=4, mfc="none", mec=AQUA, mew=1.0, ls="none", label="share of bets\nthat were bluffs")
    ax.set_title(f"Opponent {o}")
    ax.set_xticks([0, 4, 12])
    ax.set_xlabel("hands shown")
    ax.set_ylim(0, 1)
axes[0].set_ylabel("bluff rating / E[$b$]")
axes[0].legend(frameon=False, fontsize=5.8, loc="upper left", handlelength=1.6)
fig.tight_layout(w_pad=0.3)
fig.savefig(FIG / "fig_learning.pdf")
plt.close(fig)

# =============================================================== 9. design table counts and misc
section("misc")
print("slider untouched: win %.2f, bluff %.2f" % ((t.win_moved == 0).mean(), (t.bluff_moved == 0).mean()))
print("Part 2 own strength by opponent x action:\n", p2.groupby(["opponent", "test_actions"]).own_strength.mean().round(2))
print("median decision time (s):", round(t.rt_decision_ms.median() / 1000, 1))
bluff_tab.to_csv(GEN / "bluff_readings.csv", index=False)
win_tab.to_csv(GEN / "win_anchoring.csv", index=False)
ind.to_csv(GEN / "individual.csv")
