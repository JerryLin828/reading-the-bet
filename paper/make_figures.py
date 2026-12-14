"""Paper figures for 'Reading the Bet'. Run from anywhere:

    <repo>/.venv/bin/python paper/make_figures.py <path to reading-the-bet repo>

Reads the repo's simulation tables (results/full/tables) and human trials
(results/human/trials.csv, param_sweep.csv) and writes PDFs to paper/figures/.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(sys.argv[1])
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# Reference categorical palette, first three slots (validated all-pairs).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "lines.linewidth": 1.6, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


# ---------- Fig. 2: model predictions (simulation E1) ----------
e1 = pd.read_csv(REPO / "results/full/tables/e1.csv")
opp = {"A: bets strong hands": ("A (bets strong)", BLUE),
       "C: bets strong + some weak": ("C (strong + some weak)", AQUA),
       "B: bets weak hands": ("B (bets weak)", ORANGE)}
panels = [("full Bayesian", "Full Bayesian"), ("forgetting", r"Forgetting ($\lambda$=0.8)"),
          ("frequency heuristic", "Frequency heuristic"), ("fixed style", "Fixed style")]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.75), sharey=True)
for ax, (m, title) in zip(axes, panels):
    d = e1[e1.model == m].groupby(["history", "n_hands"]).p_lose
    mean, lo, hi = d.mean().unstack(0), d.quantile(0.025).unstack(0), d.quantile(0.975).unstack(0)
    for h, (lab, col) in opp.items():
        ax.fill_between(mean.index, lo[h], hi[h], color=col, alpha=0.15, lw=0)
        ax.plot(mean.index, mean[h], color=col, label=lab)
        ax.plot(mean.index[-1], mean[h].iloc[-1], "o", color=col, ms=4, mec="white", mew=0.8)
    ax.set_title(title)
    if m in ("frequency heuristic", "fixed style"):
        ax.text(9, 0.66, "A = B = C", ha="center", fontsize=7, color=INK)
    ax.set_xlabel("hands of history")
    ax.set_xticks([4, 8, 12, 16])
axes[0].set_ylabel("P(observer loses)")
axes[0].set_ylim(0.1, 0.8)
axes[-1].legend(loc="lower right", frameon=False, handlelength=1.4)
fig.tight_layout(w_pad=0.6)
fig.savefig(OUT / "fig_simulation.pdf")
plt.close(fig)

# ---------- human data ----------
t = pd.read_csv(REPO / "results/human/trials.csv")
# fixed style and the heuristic agree within 0.004 on P(win) here; plot the heuristic
t["card_p_win"] = t.heuristic_p_win
t["card_bluff"] = t.heuristic_bluff
p2 = t[t.part == 2]
keys = ["opponent", "test_actions", "n_hands"]
cm = p2.groupby(keys).agg(h_win=("p_win", "mean"), h_win_se=("p_win", "sem"),
                          h_bluff=("p_bluff", "mean"), h_bluff_se=("p_bluff", "sem"),
                          full_win=("full_p_win", "mean"), full_bluff=("full_bluff", "mean"),
                          fg_win=("forgetting_p_win", "mean"), fg_bluff=("forgetting_bluff", "mean"),
                          card_win=("card_p_win", "mean"), card_bluff=("card_bluff", "mean"),
                          n=("participant_id", "nunique")).reset_index()

# ---------- Fig. 3: condition means ----------
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.15))
x = np.arange(len(cm))
labels = [f"{o}{n}\n{'bet' if a == 'bet-bet' else 'check'}" for o, a, n in zip(cm.opponent, cm.test_actions, cm.n_hands)]
series = [("full", "Full Bayesian", BLUE, "o"), ("fg", "Forgetting", ORANGE, "D"),
          ("card", "Card-only (heuristic; fixed $\\approx$ same)", AQUA, "^")]
for ax, (what, title) in zip(axes, [("win", "Win rating (rescaled 0-1)"), ("bluff", "Bluff rating (rescaled 0-1)")]):
    for i, (k, lab, col, mk) in enumerate(series):
        ax.plot(x + (i - 1) * 0.16, cm[f"{k}_{what}"], mk, color=col, ms=4, mec="white", mew=0.6, label=lab, ls="none")
    ax.errorbar(x + 0.32, cm[f"h_{what}"], yerr=cm[f"h_{what}_se"], fmt="s", color=INK, ms=4, elinewidth=1,
                capsize=0, label="People (mean $\\pm$ SEM)")
    for b in (3.5, 7.5):
        ax.axvline(b + 0.08, color=INK2, lw=0.5, ls=":")
    ax.set_xticks(x + 0.08)
    ax.set_xticklabels(labels, fontsize=6.3)
    ax.set_ylim(0, 1)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("judgment")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT / "fig_conditions.pdf")
plt.close(fig)

# ---------- Fig. 4: scatter human vs model, condition level ----------
fig, axes = plt.subplots(2, 2, figsize=(3.3, 3.1))
mark = {"A": ("o", BLUE), "B": ("s", ORANGE), "C": ("^", AQUA)}
for row, (what, ylab) in enumerate([("win", "people: win"), ("bluff", "people: bluff")]):
    for col, (k, title) in enumerate([("full", "Full Bayesian"), ("card", "Card-only")]):
        ax = axes[row, col]
        xm, yh = cm[f"{k}_{what}"], cm[f"h_{what}"]
        for o, (mk, c) in mark.items():
            s = cm.opponent == o
            ax.errorbar(xm[s], yh[s], yerr=cm[f"h_{what}_se"][s], fmt=mk, color=c, ms=4, mec="white", mew=0.5,
                        elinewidth=0.7, label=f"opponent {o}")
        r = np.corrcoef(xm, yh)[0, 1] if xm.std() > 1e-6 else np.nan
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls="--")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1])
        txt = f"r = {r:.2f}"
        if k == "card" and what == "bluff":
            txt = f"predictions span {xm.min():.2f}-{xm.max():.2f}"
        ax.text(0.04, 0.9, txt, transform=ax.transAxes, fontsize=7)
        if row == 0:
            ax.set_title(title)
        ax.set_xlabel(f"model: {'P(win)' if what == 'win' else 'est. bluff rate'}", fontsize=7)
        if col == 0:
            ax.set_ylabel(ylab)
axes[0, 0].legend(loc="lower right", frameon=False, fontsize=6, handletextpad=0.2, borderaxespad=0.1)
fig.tight_layout(h_pad=0.6, w_pad=0.6)
fig.savefig(OUT / "fig_scatter.pdf")
plt.close(fig)

# ---------- Fig. 5: prior concentration per response ----------
sw = pd.read_csv(REPO / "results/human/param_sweep.csv")
f = sw[sw.model == "full"].sort_values("param")
fig, ax = plt.subplots(figsize=(3.3, 1.9))
for col_, lab, c, mk in [("bluff", "Bluff ratings", ORANGE, "s"), ("win", "Win ratings", BLUE, "o"),
                         ("choice", "Choices", AQUA, "^")]:
    y = f[col_] - f[col_].max()
    ax.plot(f.param, y, marker=mk, color=c, ms=4, mec="white", mew=0.6, label=lab)
    best = f.param.iloc[int(np.argmax(f[col_]))]
    ax.annotate(f"$\\kappa$={best:g}", (best, 0), textcoords="offset points", xytext=(0, 4), ha="center",
                fontsize=6.5, color=INK)
ax.axvline(7, color=INK2, lw=0.6, ls=":")
ax.set_xscale("log")
ax.set_xticks(f.param)
ax.set_xticklabels([f"{p:g}" for p in f.param])
ax.minorticks_off()
ax.set_xlabel(r"prior concentration $\kappa$ (baseline 7, dotted)")
ax.set_ylabel(r"$\Delta$ CV log-lik." "\n(vs. best)")
ax.set_ylim(-34, 5)
ax.legend(frameon=False, loc="lower left", ncol=1, fontsize=6.5)
fig.tight_layout()
fig.savefig(OUT / "fig_kappa.pdf")
plt.close(fig)

# ---------- Fig.: learning from random hands (E2) and cover-story prior (E3) ----------
e2 = pd.read_csv(REPO / "results/full/tables/e2.csv")
e3 = pd.read_csv(REPO / "results/full/tables/e3.csv")
fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.75))
styles = [("tight", "Tight ($b$=0.1, $v$=0.9)", 0.1), ("balanced", "Balanced (0.3, 0.7)", 0.3),
          ("loose", "Loose (0.6, 0.8)", 0.6)]
mstyle = [("full Bayesian", "Full Bayesian", BLUE, "-"), ("forgetting", "Forgetting", ORANGE, "--"),
          ("frequency heuristic", "Freq. heuristic", AQUA, "-."), ("fixed style", "Fixed style", INK2, ":")]
for ax, (st, title, tb) in zip(axes[:3], styles):
    q = e2[e2["style"] == st].groupby(["model", "n_hands"]).b_estimate.mean().unstack(0)
    for m, lab, c, ls in mstyle:
        ax.plot(q.index, q[m], color=c, ls=ls, lw=1.3, label=lab)
    ax.axhline(tb, color=INK, lw=0.6)
    ax.text(1, tb - 0.015, "true $b$", fontsize=6.5, ha="left", va="top", color=INK)
    ax.set_title(title)
    ax.set_xlabel("random hands observed")
    ax.set_ylim(0, 0.7)
axes[0].set_ylabel("estimated $b$")
axes[0].legend(frameon=False, fontsize=6, loc="upper right", handlelength=2.2)
ax = axes[3]
q = e3.groupby(["history", "prior", "n_hands"]).p_lose.mean().unstack(1)
gap = (q.iloc[:, 0] - q.iloc[:, 1]).unstack(0)  # default - told "bluffs a lot"
for h, (lab, col) in opp.items():
    ax.plot(gap.index, gap[h], color=col, label=lab.split(" ")[0])
ax.set_title("Cover story (full Bayesian)")
ax.set_xlabel("hands of history")
ax.set_ylabel("drop in P(lose) from\n\"bluffs a lot\"", fontsize=7)
ax.set_ylim(0, 0.22)
ax.legend(frameon=False, fontsize=6.5, title="opponent", title_fontsize=6.5)
fig.tight_layout(w_pad=0.7)
fig.savefig(OUT / "fig_sim_extra.pdf")
plt.close(fig)

cm.to_csv(OUT / "condition_means_for_paper.csv", index=False)
print("wrote", sorted(p.name for p in OUT.iterdir()))
