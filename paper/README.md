# Paper scripts

Extra analyses and figures for the write-up ("Reading the Bet", 9.66 final project).
They build on the repo's pipeline (`src/bluff/analysis.py`, `predict.py`) and read only
committed, anonymous outputs: `results/human/trials.csv`, `participants.csv`,
`param_sweep.csv`, `results/full/tables/`, and `stimuli/`.

```bash
.venv/bin/pip install -e ".[paper]"                      # adds statsmodels
.venv/bin/python paper/make_figures.py .                 # simulation + condition figures -> paper/figures/
.venv/bin/python paper/extended_analyses.py .            # bootstrap CIs, nested CV, bluff-share analysis,
                                                         #   choices, individual differences -> paper/figures/, paper/generated/
.venv/bin/python paper/robustness_checks.py .            # CV bootstrap, regressions, alternative strength adjustments
```

The main results (model comparison, card-adjusted A/B contrasts and their robustness checks)
come from `scripts/analyze.py`, written to `results/human/`.
