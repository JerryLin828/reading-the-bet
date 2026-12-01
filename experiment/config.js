// Study settings. Edit these before running the study.
window.STUDY_CONFIG = {
  // DataPipe experiment ID (https://pipe.jspsych.org; data goes to Google Drive).
  // Empty means pilot mode: the final screen offers a download of the data file.
  // DataPipe settings to match: accept new data on, base64 off, conditions in
  // sequence on with 2 conditions (one per stimulus version), no session limit.
  datapipe_experiment_id: "IiOjMxcbfNHp",

  // Show the opponent's cards after every decision. Engaging, but participants
  // may learn the task's structure from it across trials. Off by default;
  // the practice hand always shows feedback, and everyone sees a summary at the end.
  per_trial_feedback: false,

  // Where to send participants when they finish (e.g. a Prolific completion link).
  completion_url: "",

  // Animation timing in milliseconds.
  history_row_ms: 250,
  deal_step_ms: 700,

  // Shown on the consent screen. Replace once course staff confirm the procedure.
  contact: "the study team (9.66 final project, MIT)",
};
