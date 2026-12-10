# Findings and decision log

Working record for *Reading the Bet* (9.66 final project, Linrui Ma and Yiwei Liang). It records what the models predict, how robust those predictions are, and how each setting was chosen. Last updated 2026-11-18 (opponent C added).

**Scope.** Every result here is a simulation: what each candidate model of the observer predicts. None of it is evidence about people. The human study has not been run.

## Reproducing everything

From `code/`, with the setup in `README.md` done:

```bash
.venv/bin/python -m pytest -q                 # 60 tests
.venv/bin/python scripts/run_simulations.py   # E1-E4 -> results/full/      (~6 s)
.venv/bin/python scripts/run_sweeps.py        # S1-S6 -> results/sweeps/    (~25 s)
.venv/bin/python scripts/make_stimuli.py      # scenarios -> stimuli/        (~2 s)
```

All runs use seed 0 and give identical output when repeated. Each output folder has a `metrics.json` with the configuration and git commit.

## 1. Main findings (baseline settings)

The test hand in E1-E4: the opponent bets both rounds against an observer hand of middling strength (40-75% chance of beating a random hand). Each number averages 12 test hands; bands in the figures span independent card draws.

**The three opponents.** All bet in the same share of their shown hands. They differ only in which hands they bet:

| Opponent | Bets (bet, bet) with | Checks (check, check) with | Implied style |
|---|---|---|---|
| **A**, honest value bettor | strong hands only | weak hands only | *b* ≈ 0, *v* ≈ 1 |
| **B**, bluffer who slow-plays | weak hands only | strong hands only | *b* ≈ 1, *v* ≈ 0 |
| **C**, realistic bluffer | all its strong hands, plus some weak ones (half of its bets are bluffs) | weak hands only | *b* ≈ 1/3, *v* ≈ 1 |

C was added on 2026-11-18 after sweep S3 showed that much of B's effect comes from B checking its strong hands (see the decision log).

**E1. Explaining away** (`results/full/figures/fig_e1_explaining_away.png`). Chance the observer's hand loses when the opponent then bets twice, after 16 hands of history:

| Model | Against A | Against C | Against B | Gap A−B | Gap A−C |
|---|---|---|---|---|---|
| Full Bayesian | 0.73 | 0.61 | 0.16 | 0.57 | 0.12 |
| Forgetting (λ = 0.8) | 0.68 | 0.58 | 0.33 | 0.34 | 0.09 |
| Frequency heuristic | 0.61 | 0.61 | 0.61 | 0 | 0 |
| Fixed style | 0.60 | 0.60 | 0.60 | 0 | 0 |

Estimated bluffing tendency *b* after 16 hands, full Bayesian: A 0.09, C 0.33, B 0.80. The heuristic models give 0.27-0.29 for all three.

Only models that use the shown cards can tell the opponents apart. The heuristic models give exactly zero gap by construction, because all three opponents have identical betting counts. C's gap from A is much smaller than B's, because C still bets every strong hand, so its bets are genuinely ambiguous.

**E2. Learning from random hands** (`fig_e2_learning.png`). Estimated bluffing tendency *b* after 30 randomly dealt, always-shown hands, averaged over 20 sessions:

| Opponent (*b*, *v*) | Full Bayesian | Forgetting | Frequency heuristic | Fixed style |
|---|---|---|---|---|
| Tight (0.1, 0.9) | 0.14 | 0.24 | 0.27 | 0.29 |
| Balanced (0.3, 0.7) | 0.28 | 0.26 | 0.26 | 0.29 |
| Loose (0.6, 0.8) | 0.51 | 0.37 | 0.46 | 0.29 |

Learning from random hands is slow, which is why the study uses constructed histories. Against the loose opponent the frequency heuristic does nearly as well as full Bayesian: frequent betting really does signal bluffing there.

**E3. Cover story** (`fig_e3_prior.png`, full Bayesian only). "This player bluffs a lot" (prior on *b* = Beta(5, 2) instead of Beta(2, 5)) lowers P(observer loses) from 0.59 to 0.41 with no history. After 16 hands the difference is 0.06 against A, 0.04 against C and 0.02 against B. Cover stories matter mostly when history is short.

**E4. Candidate study conditions** (`fig_e4_conditions.png`). Range of P(observer loses) across the four models, per condition:

| History | Betting frequency | A (bets strong) | B (bets weak) | C (bets mixed) |
|---|---|---|---|---|
| 3 hands | low | 0.06 | 0.20 | 0.02 |
| 3 hands | high | 0.06 | 0.19 | 0.03 |
| 12 hands | low | 0.12 | 0.45 | 0.05 |
| 12 hands | high | 0.14 | 0.38 | 0.04 |

B conditions separate the models best. A conditions are weaker tests, because the default prior already expects bets to be mostly honest. **C conditions barely separate the models on their own:** C's implied style (*b* ≈ 1/3, *v* ≈ 1) is close to the default prior (*b* ≈ 0.29, *v* ≈ 0.71), so every model reads C's bet about the same way. C's value is as a *contrast* with A (full Bayesian gap 0.12, heuristics 0) and as a realistic check that people aren't relying only on B's unusual slow-playing. A per-condition spread cannot show that contrast; it shows up only when A and C are compared.

## 2. Robustness sweeps

Each sweep changes one setting and keeps everything else at baseline. The summary is the A/B gap from E1: P(observer loses | A bets twice) minus P(observer loses | B bets twice). Figures: `results/sweeps/figures/fig_sweeps_gap.png` and `fig_s5_style_grid.png`. Full tables: `results/sweeps/tables/`.

Across every sweep, **fixed style and the frequency heuristic stay at exactly 0** and **full Bayesian always has the largest gap**, with forgetting in between. The model ranking never changes; only the size of the gaps does.

The bands for full Bayesian have zero width. Its likelihood depends only on how many bets and checks fell in each strength bucket, and the constructed histories fix those counts, so different card draws give identical answers. Forgetting also depends on the order of hands, so it varies.

**S1. Weak/strong cutoffs** (12 hands). Full Bayesian gap: 0.40 at (0.25, 0.75), 0.49 at (0.30, 0.70), 0.52 at the baseline (1/3, 2/3), 0.57 at (0.40, 0.60). The cutoffs change the size but not the direction.

**S2. Prior on style** (12 hands). This is the largest influence on effect size. Full Bayesian gap: 0.66 with a uniform prior, 0.61 with weak concentration (3.5), 0.52 at baseline (7), 0.39 strong (14), 0.22 very strong (35). Moving the mean bluff rate to 0.5 barely matters (0.50). How much the prior resists evidence, not where it sits, sets how far the model updates.

**S3. How extreme opponent B is** (16 hands). The most important sweep. The baseline B *bets weak hands and checks strong ones*. A more realistic bluffer bets some weak hands but never slow-plays strong ones (every check is a weak hand):

| Opponent B | Gap in P(lose), full Bayesian | Gap in estimated bluff rate |
|---|---|---|
| Baseline: bets weak, checks strong | 0.57 | 0.71 |
| 100% of bets are bluffs, checks weak | 0.21 | 0.38 |
| 75% of bets are bluffs | 0.16 | 0.32 |
| 50% of bets are bluffs | 0.12 | 0.24 |
| 25% of bets are bluffs | 0.06 | 0.14 |

About two thirds of the baseline effect comes from B *checking its strong hands*, which teaches the model that B's value-betting tendency *v* is low, so B's bets cannot be strong. With a realistic bluffer who still bets strong hands, the effect is about 0.2 at most, though still clearly above zero, and the bluff-rate estimates still separate A and B. **This sweep led to adding opponent C:** the 50% row is C.

**S4. Test-hand strength** (12 hands). Full Bayesian gap: 0.57 (0.30-0.50), 0.58 (0.45-0.65, the stimulus range), 0.52 (baseline 0.40-0.75), 0.41 (0.60-0.80). Strong test hands leave less room for the opponent's history to matter.

**S5. Learning across a grid of opponent styles** (30 random hands, mean absolute error in estimated *b*). Full Bayesian errors stay at or below 0.16 everywhere. The frequency heuristic is accurate when betting frequency happens to track bluffing (e.g. 0.06 at *b* = 0.3, *v* = 0.9), but fails for loose opponents who rarely value-bet (0.38 at *b* = 0.7, *v* = 0.5). Overall mean errors: full Bayesian 0.08, frequency heuristic 0.15, forgetting 0.16, fixed style 0.21.

**S6. Grid resolution.** 40 × 40 instead of 20 × 20 changes the full Bayesian gap from 0.521 to 0.520. The grid is fine enough.

### What is robust, and what is not

- **Robust:** the qualitative prediction. Learners that use shown cards separate A from B; learners that ignore them cannot. This holds under every cutoff, prior, test-hand range and B variant tried.
- **Not robust:** the size of every effect. It depends mainly on the prior's concentration (S2) and on how B behaves (S3). Effect sizes in the paper should be stated together with these settings.
- **H2 depends on the prior.** Whether people "over-update compared with Bayes" depends on the prior we give the Bayesian model (S2). H2 should be tested by fitting the prior's concentration to participants, not by comparing them with the hand-set Beta(2, 5).

## 3. Current settings and where they came from

| Setting | Value | Source |
|---|---|---|
| Deck and hands | 52 cards; 2 private + 1 shared; Three Card Poker ranking; A-2-3 lowest straight | Design decision (see log) |
| Bets | Ante 1; bet 2 then 4 (Leduc convention); no re-raises; opponent acts first | Design decision |
| Hand strength | P(beat a random hand); round 1 averaged over the shared card | Derived from the rules |
| Strength buckets | weak < 1/3 < medium < 2/3 < strong | Hand-set; swept in S1 |
| Style | *b* = P(bet given weak), *v* = P(bet given strong), medium = (*b* + *v*)/2, same in both rounds | Hand-set structure |
| Style grid | 20 × 20, 0.025 to 0.975 | Hand-set; checked in S6 |
| Default prior | *b* ~ Beta(2, 5), *v* ~ Beta(5, 2) | Hand-set; swept in S2; to be fit |
| Cover-story prior | *b* ~ Beta(5, 2) | Hand-set; to be fit |
| Forgetting λ | 0.8 per hand of age | Hand-set; to be fit |
| Softmax β (call/fold) | 1 | Placeholder; to be fit |
| Frequency-heuristic bucket shares | round 1: 0.23 / 0.52 / 0.25; round 2: 0.33 / 0.32 / 0.35 | Derived from the strength tables |
| History construction | A bets strong hands, checks weak; B bets weak, checks strong; C bets all strong hands and some weak ones, checks weak | Hand-set; B's design swept in S3 |
| C's bluff share | 50% of C's bets are bluffs (rounded half up) | Hand-set, kept over 75% (see open decision 2); S3 covers 25-100% |
| E2 opponent styles | tight (0.1, 0.9), balanced (0.3, 0.7), loose (0.6, 0.8) | Hand-set; extended in S5 |
| Test hands | observer strength 0.40-0.75 (simulations), 0.45-0.65 (stimuli) | Hand-set; swept in S4 |
| Stimuli | 2 versions × 12 scored hands. Part 1 (4): cover story "none" or "bluffs a lot", each with one bet-bet hand (high card) and one bet-check hand (a pair or a straight/flush). Part 2 (8): opponents A, B, C × 4 or 12 shown hands, plus a second 12-hand trial for B and C (the most informative cells); every opponent bets in half its hands; within a version each opponent gets both a bet-bet and a bet-check hand, and the participant holds 4 high-card hands and 4 pairs (versions swap). 20 candidate histories per hand, keep the one where models disagree most | Hand-set. 2026-12-01: dropped betting frequency (not in the hypotheses, barely changes model separation in E4); then shortened from 16 to 12 hands and added opponent checks and varied participant hands for engagement. Checks are informative: B checks its strong hands, so a check from B should read as strength |
| Hidden answers | true styles: A (0.15, 0.85), B (0.85, 0.15), C (0.5, 0.9), no story (0.29, 0.71), "bluffs a lot" (0.7, 0.7) | Hand-set |
| Strength shown to participants | Every history hand and the participant's own hand show strength after the shared card as a percentage ("beats 73%"). Added 2026-12-01: "ace high" beats only 21% of hands when the ace is shared but 73% when it is the player's own, so names alone mislead. Removes the need for poker skill, but gives people the same strength measure the models use | Design decision |
| Participant responses | Two 1-10 ratings: "How likely is it that you will win this hand?" (compared with each model's P(win)) and the opponent's bluffing tendency (compared with the estimated *b*); then call/fold after a bet or check/bet after a check. If the participant bets, the simulated opponent calls with a medium or strong hand and folds a weak one | Design decision, 2026-12-01 |
| End-of-study benchmarks | Participant's chips vs. the full Bayesian model's best expected action on each hand ("perfect reader") and the best action knowing the opponent's cards ("best possible") | Design decision, 2026-12-01 |
| Per-trial feedback | Off: opponents' cards are revealed only after the practice hand and in an end-of-study summary, so people cannot learn the task's structure from feedback | Design decision; `experiment/config.js` |

## Human study: analysis plan and pipeline checks

Decided before looking at the data (2026-12-10).

**Cleaning.** Remove team test runs (`version_source == "url"`, i.e. opened with `?v=`, or "TEST" in the open answers) and duplicate participant IDs. Exclude real participants with fewer than 3 of 4 comprehension questions right, or a failed attention check. Flag, but keep, people who left both sliders untouched on every hand.

**Links from models to responses**, refit for every model:
- win rating (1-10) = a + b × logit(model's P(win), ties counted as half) + noise
- bluff rating (1-10) = a + b × (model's estimated bluffing tendency) + noise
- P(call or bet) = sigmoid(c + β × (EV of calling/betting − EV of folding/checking))

**Model comparison.** Leave-one-participant-out cross-validated log-likelihood, per response type, against an intercept-only null. Each model's parameter is chosen on a grid by the summed CV log-likelihood of win ratings and choices: prior concentration κ ∈ {1, 2, 3.5, 7, 14, 28} for full Bayesian and the heuristic, λ ∈ {0, 0.25, 0.5, 0.75, 0.9, 1} for forgetting.

**H1:** people's win and bluff ratings differ between A, B and C in the direction full Bayesian predicts, and more than the heuristic predicts. **H2:** a best-fitting κ below the baseline 7 means people update more from the history than the baseline model. **Check trials:** after a check, full Bayesian expects B (who checks strong hands) to look stronger than A; the interaction contrast "(A − B after a check) vs (A − B after a bet)" tests this.

**Pipeline check with simulated participants** (24 per run, answering like a given model with noise, plus one test run and two to-be-excluded people):

| Data generated by | Cleaning | Best model | Fitted parameter |
|---|---|---|---|
| full Bayesian, κ = 7 | 1 test removed, 2 excluded, 24 analyzed (12 per version) | full Bayesian (forgetting tied at λ = 1, identical) | κ = 7 |
| frequency heuristic | same | frequency heuristic (fixed style close behind) | - |
| forgetting, λ = 0.5 | same | forgetting | λ = 0.5 |
| full Bayesian, κ = 2 | same | full Bayesian | κ = 3.5 (nearest grid step) |

The comparison recovers the generating model and its parameter. One limitation shows: **the frequency heuristic and fixed style are nearly indistinguishable in this design**, because every opponent bets equally often, so there are no betting-rate differences for the heuristic to learn from. The study is built to test learning from shown cards; a betting-rate manipulation would be needed to separate those two.


## Human study: results

Data collected 2026-12-01 to 12-07 through the live study (link shared in a WeChat group). Re-run with `.venv/bin/python scripts/analyze.py`; every number below is in `results/human/` (`report.json`, `adjusted_contrasts.csv`, `model_comparison.csv`, `contrasts.csv`, `condition_means.csv`, figures).

**Sample.** 20 sessions, all from the final design (stimulus commit 5771f82), none flagged as a team test. 1 excluded for fewer than 3 of 4 comprehension questions right, so **19 analyzed**, 228 scored hands; stimulus versions 10 / 9. Everyone reported limited poker experience ("a few times" 13, "occasionally" 6). Sliders were left at the default 5 on 19% (win) and 26% (bluff) of hands; nobody left all of them untouched.

**Main result: people read the same action differently depending on the opponent's history.** Win ratings were adjusted for hand strength (residuals after regressing ratings on the fixed-style model's P(win), which knows the cards but nothing about opponents), because A's, B's and C's test hands differ. Within-person differences, in rating points (1-10 scale):

| Contrast | Mean | p | dz |
|---|---|---|---|
| A − B after the opponent **bets** | −2.07 | .007 | −0.70 |
| A − B after the opponent **checks** | +1.12 | .021 | 0.58 |
| Interaction (after check − after bet) | 3.19 | .005 | 0.74 |
| Bluff rating B − A | +4.75 | < .001 | 1.65 |
| Bluff rating C − A | +2.49 | < .001 | 1.97 |

After a **bet**, people felt more likely to win against B (who bets weak hands) than against A. After a **check**, the reverse: B checks its strong hands, so B's check read as strength. Full Bayesian predicts both directions; the frequency heuristic and fixed style predict no opponent effect at all. Robust to dropping the two earliest sessions (Dec 1 evening, possibly team members on the plain link; interaction p = .017, n = 17) and the fastest responder (median decision under 5 s; p = .003, n = 18).

**Model comparison** (leave-one-participant-out log-likelihood above the null; `fig_model_comparison.png`):

| Model | Win ratings | Bluff ratings | Choices | Best parameter |
|---|---|---|---|---|
| full Bayesian | +79.1 | +51.4 | +37.4 | κ = 7 |
| forgetting | +78.2 | +44.9 | +39.4 | λ = 0.9 |
| fixed style | +60.1 | +3.2 | +29.8 | - |
| frequency heuristic | +60.1 | +3.3 | +29.7 | κ = 28 |

Full Bayesian and forgetting fit best on every response and are close to each other (summed criterion −547.5 vs −546.3); both clearly beat the two models that ignore shown cards. Fixed style and the heuristic are indistinguishable, as the design predicted.

**H2 (over-updating).** Not supported by the model fits: the best prior concentration is the baseline κ = 7, with a flat optimum between 3.5 and 14. But bluff ratings show a short-history pattern worth reporting: after only 4 hands, people's B − A bluff gap (4.5 points) was larger than full Bayesian's (3.4 points on the same scale), while after 12 hands it was smaller (5.0 vs 5.8). People committed to "B bluffs" quickly and then moved less than the ideal learner. In `fig_condition_means.png`, B with 4 hands and a bet has a mean bluff rating of 0.89 against the model's 0.58.

**Cover story (Part 1).** "This player bluffs a lot" raised bluff ratings (by 0.24 on the 0-1 scale, about 2.2 points, p < .001), less than the models' prior implies (0.41), and did not change win ratings (+0.02, p = .67), where all models predict a shift (about +0.12). People took in the story as a belief about the player but did not carry it through to the hand.

**Other patterns** (descriptive, from `fig_condition_means.png`): people's win ratings are less extreme than any model's (compressed toward the middle). They saw C as bluffing more than full Bayesian does (C's history has half its bets as bluffs, but checks only weak hands). Against honest A's check after 12 hands, people rated their chances far lower (0.62) than the models (about 0.9), as if suspecting A might be slow-playing.

**Limitations.** 19 people, recruited from friends, all with little poker experience; 12 scored hands each, with one hand per opponent × history length × action cell per person (cells balanced across the two versions); win ratings are on a 1-10 scale mapped linearly to 0-1; the adjustment for hand strength depends on the fixed-style model's P(win) capturing how people judge their own cards.

## 4. Open decisions

1. **Reading load.** Each stimulus version has 72 history hands to read (after the 2026-12-01 redesign to 12 hands). That needs a compact one-row-per-hand display, or shorter long histories (8 instead of 12 hands). The experiment now uses one compact row per hand; the pilot should show whether 12-hand histories are still too long.
2. **C on its own is a weak test of the models (E4).** Its value is the A-versus-C contrast. The analysis should compare A and C directly, not treat C conditions as stand-alone tests. A higher bluff share (e.g. 75%) would widen the contrast at some cost in realism. **Decided 2026-11-18: keep 50%**, favoring a natural-looking player over a larger effect.
3. **Fit, don't fix, the prior's concentration, β and λ.** Needed to test H2 properly (section 2).
4. **A conditions are weaker tests (E4).** They are still needed as the reference for B and C.

## 5. Known simplifications

- Medium hands bet at (*b* + *v*)/2, and medium is the most common round-1 bucket (52%).
- The same style applies in both rounds, and round-1 strength averages away "potential", so a semi-bluff with two suited cards looks like a bluff.
- Bucket edges are sharp: strength 0.66 and 0.67 are treated differently.
- *b* and *v* are independent in the prior, while real players vary mainly in overall aggression.
- No model is recursive: every model assumes the opponent ignores how its bets will be read.
- Only one formal frequency heuristic is tested. A simpler rule ("bluff rate = how often they bet") is a possible fifth model.
