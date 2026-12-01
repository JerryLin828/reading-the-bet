# The online experiment

A jsPsych 8 study generated from `../stimuli/`. It runs in any modern browser with no build step.

## Run it locally

From `code/`:

```bash
.venv/bin/python scripts/make_stimuli.py        # if the stimuli changed
.venv/bin/python scripts/export_experiment.py   # writes experiment/stimuli/
python3 -m http.server 8765 --directory experiment
```

Then open:

- `http://localhost:8765/` for the full study (random stimulus version)
- `http://localhost:8765/?v=0` or `?v=1` to choose a version
- `http://localhost:8765/?simulate=1` to run the whole study instantly with random answers. It checks the data pipeline and uploads nothing; the data is in `window.SIM_DATA`.

The page must be served over HTTP: opening `index.html` as a file blocks loading the stimuli.

## Flow (about 15 minutes)

1. Consent and two background questions (poker experience, knowledge of hand rankings)
2. Tutorial: rules, hand rankings with examples, what participants will do
3. Comprehension check: four "which hand wins?" questions, each followed by the answer
4. Practice hand, always followed by the opponent's cards
5. **Part 1:** four players with no history, two with the cover story "Regulars at this table say this player bluffs a lot" (random order)
6. **Part 2:** twelve players, each with 4 or 12 shown hands: opponents A, B and C × 2 history lengths × 2 trials (random order), with an attention check halfway. Every opponent bets in half of its shown hands.
7. Two optional open questions, a summary of how every hand turned out, saving the data

Every hand shown (history hands and the participant's own hand) comes with its strength, the share of possible hands it beats, so that hand names like "ace high" cannot mislead.

Each poker trial: the opponent's earlier hands appear one row at a time (or all at once with "Show all now"); an animated deal; two sliders that must be moved; then call or fold.

## Saving the data

At the end, the responses are uploaded to DataPipe, which stores one JSON file per participant in your OSF project. The upload is checked properly and retried automatically three times; if it still fails, the participant can try again, and only as a last resort download the file (with a request to send it to you). Test both outcomes without the network with `?upload_test=ok` or `?upload_test=fail`.

## Settings (`config.js`)

| Setting | Default | Meaning |
|---|---|---|
| `datapipe_experiment_id` | empty | DataPipe ID; data is then uploaded to OSF automatically at the end. Empty means pilot mode: the data file is downloaded instead. |
| `per_trial_feedback` | `false` | Reveal the opponent's cards after every hand. More engaging, but participants may learn the task's structure across trials. Everyone sees a full summary at the end either way. |
| `completion_url` | empty | Where to send participants at the end (e.g. a Prolific completion link) |
| `history_row_ms`, `deal_step_ms` | 250, 700 | Animation speed |
| `contact` | placeholder | Shown on the consent screen |

## Data

One JSON file per participant (`<participant_id>_v<version>.json`), a list of jsPsych records. Every record carries `participant_id`, `stimulus_version`, `stimulus_commit`, `per_trial_feedback`, the Prolific IDs if present, screen size and start time. Records by `task`:

| `task` | Key fields |
|---|---|
| `consent` | `response` (0 = agree) |
| `background` | `response.poker_experience`, `response.knows_rankings` |
| `comprehension` | `item`, `answer`, `correct` |
| `practice`, `poker` | `scenario_id`, `part`, `condition`, `opponent_name`, `n_history`, `p_better` (0-1), `bluff_rating` (0-1), `choice` (call/fold), `outcome`, `chips_vs_fold`, `rt_history_ms`, `rt_decision_ms`, `slider_moves`, `used_show_all`, `feedback_shown` |
| `attention` | `passed` |
| `debrief_questions` | `response.strategy`, `response.confusing` |

`scenario_id` links each trial to `../stimuli/version_<k>.json`, which holds every model's prediction for it.

**Suggested exclusions** (decide before looking at the data): fewer than 3 of 4 comprehension items correct, or a failed attention check.

## Before running it for real

- **Course approval** for an anonymous online study, and the final consent text (`contact` in `config.js`).
- **Hosting:** the study is served from the personal site at https://jerrylin828.github.io/reading-the-bet/. `scripts/deploy_experiment.sh` refreshes the stimuli and copies this folder into the site repo's `public/reading-the-bet/` (the site is a Next.js static export, so `public/` is served as-is); then commit and push in the site repo, and GitHub Actions redeploys the site. The stimulus files contain the opponents' hidden cards (used for the end-of-study summary), so a curious participant could look them up; that matters little for an unpaid anonymous study.
- **DataPipe** (one-time setup, about 10 minutes, done by you with your own accounts):
  1. Create an OSF project (osf.io) for the study, and an OSF personal access token with write access (OSF → Settings → Personal access tokens).
  2. Sign in at pipe.jspsych.org, add the OSF token in your account settings, and create a new experiment linked to the OSF project.
  3. Turn on **data collection** for the experiment (it starts off), and optionally JSON validation.
  4. Copy the experiment ID into `datapipe_experiment_id` in `config.js`.
  5. Do one test run and check that the file appears in the OSF project.
- **Pilot** with 3-5 people: timing, clarity, and that their data files load in the analysis.

## Library versions

`lib/` holds local copies of jsPsych 8.3.0, plugin-html-button-response, plugin-survey-html-form and plugin-call-function 2.1.0, and @jspsych-contrib/plugin-pipe 0.6.0 (all MIT licensed), so the study runs without a CDN.
