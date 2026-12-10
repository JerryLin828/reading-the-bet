# Reading the Bluff: computational models

9.66 final project (Linrui Ma, Yiwei Liang). Bayesian models of how people infer an opponent's hidden hand and betting style in a two-round, three-card poker game. The study design is in `../design.md`.

## The game

A richer variant of Leduc Hold'em (Southey et al., 2005). Each player antes 1 and gets two private cards from a 52-card deck. Round 1 is a betting round (bet size 2), then one shared card is revealed, then round 2 (bet size 4). Player 0 acts first in each round; there are no re-raises. Hands are the two private cards plus the shared card, ranked like Three Card Poker: straight flush > three of a kind > straight > flush > pair > high card.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
npm install
```

## Commands

```bash
.venv/bin/python -m pytest -q                    # tests
.venv/bin/python scripts/build_strength_tables.py # writes data/tables.npz and data/tables.json
npx webppl webppl/hello.wppl                      # WebPPL smoke test
.venv/bin/python scripts/run_simulations.py --quick  # small smoke run -> results/quick/
.venv/bin/python scripts/run_simulations.py          # full seeded run (~6 s) -> results/full/
```

```bash
.venv/bin/python scripts/run_sweeps.py               # robustness sweeps S1-S6 (~25 s) -> results/sweeps/
.venv/bin/python scripts/make_stimuli.py             # experiment scenarios -> stimuli/
```

```bash
.venv/bin/python scripts/export_experiment.py        # browser copy of the stimuli -> experiment/stimuli/
python3 -m http.server 8765 --directory experiment  # run the online study at http://localhost:8765/
```

The online experiment (jsPsych) lives in `experiment/`; see `experiment/README.md` for the flow, settings, data format and deployment.

### Analyzing the human data

Download every file from the Google Drive folder DataPipe writes to into `data/raw/` (never committed), then:

```bash
.venv/bin/python scripts/analyze.py          # data/raw -> results/human (~5 s)
```

It removes team test runs (opened with `?v=`, or "TEST" in the answers) and duplicates, applies the exclusions (fewer than 3 of 4 comprehension checks, failed attention check), fits all four models (each model's link to the 1-10 ratings and to call/fold choices, its parameter on a grid), compares them with leave-one-participant-out cross-validation, tests the A/B/C, check-vs-bet and cover-story contrasts, and writes tables, `report.json` and figures to `results/human/`.

To check the pipeline without real data, simulate participants who answer like a given model:

```bash
.venv/bin/python scripts/simulate_participants.py --model full --n 24
.venv/bin/python scripts/analyze.py --data data/sim/full --out results/sim/full
```

**`results/FINDINGS.md`** records the main findings, the robustness sweeps, every hand-set setting with its source, and the decision log of how the design was settled.

`stimuli/version_<k>.json` holds one counterbalanced set of 16 scenarios (4 cover-story trials, 12 history trials against opponents A, B and C) plus "which hand wins?" comprehension items. Each scenario has what the participant sees (`cover_story`, `history`, `test`), every model's predictions, and a hidden `answer` for scoring. **Never show `answer` before the participant responds.** `stimuli/summary.csv` lists all scenarios in one table.

`results/full/` holds `tables/e1-e4.csv`, `figures/fig_e1-e4*.png`, and `metrics.json` (config, seed, git commit, key numbers). Re-running with the same seed gives identical output.

| Experiment | Question |
|---|---|
| E1 explaining away | Opponents A, B and C bet equally often but bet different hands (A strong, B weak, C strong plus some bluffs). How does each model read their next bet? |
| E2 learning | How fast does each model's estimate of the bluffing tendency approach the truth, for simulated tight, balanced and loose opponents? |
| E3 prior | How long does a cover story ("this player bluffs a lot") keep affecting the full Bayesian model's judgment? |
| E4 conditions | For the planned study conditions, where do the four models disagree most? |

## Layout

| Path | Contents |
|---|---|
| `src/bluff/cards.py` | Card encoding: `card = (rank - 2) * 4 + suit` |
| `src/bluff/evaluator.py` | Three-card hand ranking |
| `src/bluff/game.py` | Game rules, legal actions, payoffs, private observations |
| `src/bluff/strength.py` | Hand-strength tables (probability of beating a random hand) |
| `src/bluff/opponent.py` | Opponent styles (b, v), strength buckets, hand and history simulation |
| `src/bluff/inference.py` | Exact Bayesian inference over style and current hand (Python reference) |
| `src/bluff/models.py` | The four candidate models (full Bayesian, fixed style, frequency heuristic, forgetting) with a shared prediction format |
| `src/bluff/stimuli.py` | Controlled histories and test hands |
| `src/bluff/experiments.py` | Seeded simulation experiments E1-E4 |
| `src/bluff/sweeps.py` | Robustness sweeps (cutoffs, priors, opponent B, test hands, style grid, grid resolution) |
| `src/bluff/data.py` | Loading and cleaning participant files (tests, duplicates, exclusions) |
| `src/bluff/predict.py` | Model predictions for the experiment's scenarios, with adjustable parameters |
| `src/bluff/analysis.py` | Fitting the models to people, cross-validated model comparison, contrasts |
| `src/bluff/scenarios.py` | Experiment scenarios: picks histories where the models disagree most, attaches predictions |
| `src/bluff/wppl.py` | Runs the WebPPL model from Python |
| `webppl/opponent_model.wppl` | The same Bayesian model in WebPPL (cross-checked against Python in the tests) |
| `scripts/` | Table building and, later, simulations |
| `webppl/` | WebPPL models |