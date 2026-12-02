// Study timeline: consent, background, tutorial, comprehension check, practice,
// Part 1 (cover stories), Part 2 (opponent histories), wrap-up, data saving.
//
// URL options:  ?v=0|1  pick a stimulus version (default: DataPipe's next condition,
//                       which alternates versions so they stay balanced)
//               ?simulate=1  run the whole study instantly with random answers
//                            (for testing the data pipeline; nothing is uploaded)
//               ?upload_test=ok|fail  fake the upload result (no network)

(async function () {
  const CFG = window.STUDY_CONFIG;
  const params = new URLSearchParams(window.location.search);
  const simulate = params.get("simulate") === "1";

  // Choose the stimulus version. Asking DataPipe advances its counter, so tests
  // and simulations pass ?v= (or have no ID) and never use up a condition.
  const index = await (await fetch("stimuli/index.json")).json();
  const nVersions = index.versions.length;
  const vParam = params.get("v");
  let versionIndex, versionSource;
  if (vParam !== null && index.versions[Number(vParam)]) {
    versionIndex = Number(vParam);
    versionSource = "url";
  } else {
    versionIndex = Math.floor(Math.random() * nVersions);
    versionSource = "random";
    if (CFG.datapipe_experiment_id && !simulate && !params.get("upload_test")) {
      try {
        const condition = await Promise.race([
          jsPsychPipe.getCondition(CFG.datapipe_experiment_id),
          new Promise((resolve) => setTimeout(() => resolve(null), 5000)),
        ]);
        if (Number.isInteger(condition)) {
          versionIndex = condition % nVersions;
          versionSource = "datapipe";
        }
      } catch (e) {
        console.warn("DataPipe condition assignment failed; using a random version.", e);
      }
    }
  }
  const S = await (await fetch(`stimuli/${index.versions[versionIndex]}`)).json();

  const participantId = Math.random().toString(36).slice(2, 10);
  if (!CFG.datapipe_experiment_id && !simulate) {
    console.warn("Pilot mode: no DataPipe ID in config.js, so data will be downloaded, not uploaded.");
  }
  const jsPsych = initJsPsych({
    show_progress_bar: true,
    auto_update_progress_bar: true,
    message_progress_bar: "Progress",
  });
  jsPsych.data.addProperties({
    participant_id: participantId,
    stimulus_version: S.version,
    version_source: versionSource,
    stimulus_commit: S.git_commit,
    per_trial_feedback: CFG.per_trial_feedback,
    prolific_pid: params.get("PROLIFIC_PID") || "",
    study_id: params.get("STUDY_ID") || "",
    session_id: params.get("SESSION_ID") || "",
    screen: `${window.innerWidth}x${window.innerHeight}`,
    started_at: new Date().toISOString(),
  });

  const page = (html, button = "Continue", extra = {}) => ({
    type: jsPsychHtmlButtonResponse,
    stimulus: `<div class="pk-page">${html}</div>`,
    choices: [button],
    data: { task: "instructions" },
    ...extra,
  });

  // --- consent and background ----------------------------------------------------
  const consent = {
    type: jsPsychHtmlButtonResponse,
    stimulus: `<div class="pk-page">
      <h2>Reading the bet</h2>
      <p>This is a short study about how people read other players in a simple card game. It takes about 12 minutes.</p>
      <p>You will watch some players' earlier hands, then decide whether to call their bets. There are no right or wrong ways to think about it; we are interested in your judgments.</p>
      <p>Participation is voluntary and anonymous: we do not record your name or any contact details. You can stop at any time by closing this window. Questions: ${CFG.contact}.</p>
      <p>Do you agree to take part?</p></div>`,
    choices: ["I agree", "I do not agree"],
    data: { task: "consent" },
    simulation_options: { data: { response: 0 } },
    on_finish: (d) => { if (d.response !== 0) jsPsych.abortExperiment("<div class='pk-page'><p>Thank you. You can close this window.</p></div>"); },
  };

  const background = {
    type: jsPsychSurveyHtmlForm,
    preamble: "<div class='pk-page'><h2>About you</h2></div>",
    html: `<div class="pk-page pk-form">
      <p>How much poker have you played?</p>
      ${["never", "a few times", "occasionally", "regularly"].map((o) =>
        `<label><input type="radio" name="poker_experience" value="${o}" required> ${o}</label>`).join("")}
      <p>Do you know which poker hands beat which (pair, flush, straight, and so on)?</p>
      ${["yes", "somewhat", "no"].map((o) =>
        `<label><input type="radio" name="knows_rankings" value="${o}" required> ${o}</label>`).join("")}
    </div>`,
    button_label: "Continue",
    data: { task: "background" },
  };

  // --- tutorial ---------------------------------------------------------------------
  const exampleRows = S.examples.map((e) =>
    `<tr><td>${e.type}</td><td>${cardsHTML(e.cards, { small: true })}</td><td>${e.name}</td></tr>`).join("");

  const tutorial = [
    page(`<h2>The game</h2>
      <p>Two players each get <b>two private cards</b> from a normal 52-card deck. Each puts 1 chip in the pot.</p>
      <p><b>Round 1.</b> The first player either <span class="pk-pill pk-pill-check">checks</span> (bets nothing) or <span class="pk-pill pk-pill-bet">bets</span> 2 chips. If they bet, the other player calls (matches the bet) or folds (gives up and loses what they put in).</p>
      <p>Then one <b>shared card</b> is turned face up. It belongs to both players.</p>
      <p><b>Round 2.</b> The same, but the bet is 4 chips.</p>
      <p>At the end, each player's hand is their <b>two cards plus the shared card</b>, and the better three-card hand wins the pot.</p>
      <div class="pk-demo">${cardsHTML(["Kh", "9c"])}<span class="pk-plus">+</span>${cardHTML("Ks")}<span class="pk-plus">=</span><span>pair of kings</span></div>`),
    page(`<h2>Which hands win</h2>
      <p>With three cards, hands rank from best to worst like this. Within a type, higher cards win.</p>
      <table class="pk-table pk-rankings"><thead><tr><th>Type</th><th>Examples</th><th>Name</th></tr></thead><tbody>${exampleRows}</tbody></table>
      <p class="pk-muted">Most hands are just "high card", so even an ace-high hand beats many others. A straight beats a flush here because it is rarer with three cards.</p>
      <p>To make this easier, every hand you see comes with its <b>strength after the shared card</b> (like the flop in Texas Hold'em): the share of possible hands it beats. For example, ${strengthHTML(0.82)} means the hand beats 82% of the hands the other player could have. The same name can mean different strengths: if the shared card is an ace, <i>everyone</i> has at least ace high, so ace high is then weak.</p>`),
    page(`<h2>What you will do</h2>
      <p>You will meet several different players. For most of them, you first see <b>their last few hands</b> against other people: their cards, whether they bet or checked, and how each hand ended.</p>
      <p>Then you play one hand against them. They bet in round 1, and you call. After the shared card, they either <b>bet again</b> or <b>check</b>. Before you decide, you answer two questions on a scale from 1 to 10:</p>
      <ol><li>How likely is it that you will win this hand?</li><li>When they have a weak hand, how often do they bet anyway (bluff)?</li></ol>
      <p>Then you choose: if they bet, <b>call</b> or <b>fold</b>; if they checked, <b>check</b> or <b>bet</b> 4 chips yourself.</p>
      <p>Each player has their own style, and what you learn about one player says nothing about the next. First, a quick check of the hand rankings.</p>`),
  ];

  // --- comprehension check -----------------------------------------------------------
  const comprehension = S.comprehension.flatMap((item, i) => [
    {
      type: jsPsychHtmlButtonResponse,
      stimulus: `<div class="pk-page"><h3>Check ${i + 1} of ${S.comprehension.length}: which hand wins?</h3>
        <div class="pk-vs"><div><div class="pk-seat-label">Hand A</div>${cardsHTML(item.hand_a)}</div>
        <div><div class="pk-seat-label">Hand B</div>${cardsHTML(item.hand_b)}</div></div></div>`,
      choices: ["Hand A", "Hand B"],
      data: { task: "comprehension", item: i, answer: item.answer },
      on_finish: (d) => { d.correct = (d.response === 0 ? "a" : "b") === item.answer; },
    },
    {
      type: jsPsychHtmlButtonResponse,
      stimulus: () => {
        const last = jsPsych.data.getLastTrialData().values()[0];
        const msg = last.correct ? "<b>Correct.</b>" : "<b>Not quite.</b>";
        return `<div class="pk-page"><p>${msg} Hand A is <b>${item.hand_a_name}</b> and hand B is <b>${item.hand_b_name}</b>, so hand ${item.answer.toUpperCase()} wins.</p></div>`;
      },
      choices: ["Continue"],
      data: { task: "comprehension_feedback" },
    },
  ]);

  // --- trials --------------------------------------------------------------------------
  const pokerTrial = (scenario, label, feedback) => ({
    type: jsPsychPokerTrial,
    scenario,
    label,
    feedback,
    row_ms: CFG.history_row_ms,
    step_ms: CFG.deal_step_ms,
    data: { task: scenario.id === "practice" ? "practice" : "poker" },
  });

  const part1 = jsPsych.randomization.shuffle(S.scenarios.filter((s) => s.part === 1));
  const part2 = jsPsych.randomization.shuffle(S.scenarios.filter((s) => s.part === 2));
  const total = part1.length + part2.length;
  let n = 0;
  const label = () => `Hand ${++n} of ${total}`;
  const part1Trials = part1.map((s) => pokerTrial(s, label(), CFG.per_trial_feedback));
  const part2Trials = part2.map((s) => pokerTrial(s, label(), CFG.per_trial_feedback));

  const attention = {
    type: jsPsychHtmlButtonResponse,
    stimulus: `<div class="pk-page"><h3>Quick check</h3><p>To show you are reading carefully, please click <b>"Diamonds"</b> below.</p></div>`,
    choices: jsPsych.randomization.shuffle(["Hearts", "Diamonds", "Clubs", "Spades"]),
    data: { task: "attention" },
  };
  attention.on_finish = (d) => { d.passed = attention.choices[d.response] === "Diamonds"; };
  part2Trials.splice(Math.floor(part2Trials.length / 2), 0, attention);

  // --- wrap-up -------------------------------------------------------------------------
  const feedbackForm = {
    type: jsPsychSurveyHtmlForm,
    preamble: "<div class='pk-page'><h2>Almost done</h2></div>",
    html: `<div class="pk-page pk-form">
      <p>How did you decide whether a player was bluffing? (optional)</p>
      <textarea name="strategy" rows="3"></textarea>
      <p>Was anything confusing? (optional)</p>
      <textarea name="confusing" rows="2"></textarea></div>`,
    button_label: "Continue",
    data: { task: "debrief_questions" },
  };

  const summary = {
    type: jsPsychHtmlButtonResponse,
    stimulus: () => {
      const trials = jsPsych.data.get().filter({ task: "poker" }).values();
      const scen = (d) => S.scenarios.find((x) => x.id === d.scenario_id);
      const total = (f) => trials.reduce((a, d) => a + f(d), 0);
      const mine = total((d) => d.chips);
      const ideal = total((d) => scen(d).benchmarks.ideal_chips);
      const best = total((d) => scen(d).benchmarks.hindsight_chips);
      const signed = (x) => (x > 0 ? `+${x}` : `${x}`);
      const rows = trials.map((d) => {
        const sc = scen(d);
        return `<tr><td>${d.opponent_name}</td><td>${sc.test.own_hand}</td><td>${d.choice}</td>
          <td>${cardsHTML(sc.answer.opponent_cards, { small: true })} ${sc.answer.opponent_hand}</td>
          <td>${signed(d.chips)}</td><td>${signed(sc.benchmarks.ideal_chips)}</td><td>${signed(sc.benchmarks.hindsight_chips)}</td></tr>`;
      }).join("");
      const saved = upload.ok
        ? `<p class="pk-saved">Thank you! Your responses are saved, so you can close this window whenever you like.</p>`
        : `<p class="pk-saved">Thank you! Your responses were downloaded as <b>${filename}</b>. Please send that file to ${CFG.contact}.</p>`;
      return `<div class="pk-page"><h2>How you did</h2>${saved}
        <div class="pk-score-cards">
          <div><span class="pk-muted">Your chips</span><b>${signed(mine)}</b></div>
          <div><span class="pk-muted">A perfect reader of the players</span><b>${signed(ideal)}</b></div>
          <div><span class="pk-muted">Best possible, knowing every card</span><b>${signed(best)}</b></div>
        </div>
        <p class="pk-muted">The "perfect reader" makes the best choice from each player's history alone, without seeing their cards. That is the realistic target; "best possible" needs perfect knowledge, so nobody can expect to reach it.</p>
        <table class="pk-table"><thead><tr><th>Player</th><th>Your hand</th><th>You</th><th>They had</th><th>You won</th><th>Perfect reader</th><th>Best possible</th></tr></thead><tbody>${rows}</tbody></table>
        <p class="pk-muted">The players were simulated, each with a fixed style of betting. We are studying how people learn a player's style from their earlier hands.</p></div>`;
    },
    // The last screen: data is already saved, so there is nothing to press
    // unless a completion link (e.g. Prolific) is configured.
    choices: CFG.completion_url ? ["Return to the study site"] : [],
    on_finish: () => { if (CFG.completion_url) window.location.href = CFG.completion_url; },
    data: { task: "summary" },
  };

  // --- saving -------------------------------------------------------------------------
  // Upload to DataPipe (which stores the file on OSF). We call DataPipe ourselves rather
  // than through the pipe plugin's trial, because that trial counts a network failure as a
  // success. Three automatic attempts, then the participant can retry; downloading the
  // file is only the last resort. ?upload_test=ok|fail fakes the result without network.
  const filename = `${participantId}_v${S.version}.json`;
  const upload = { ok: false, attempts: 0, error: "", downloaded: false };
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  async function uploadOnce() {
    const test = params.get("upload_test");
    if (test === "ok") return { ok: true };
    if (test === "fail") return { ok: false, error: "simulated failure (upload_test=fail)" };
    try {
      const res = await jsPsychPipe.saveData(CFG.datapipe_experiment_id, filename, jsPsych.data.get().json());
      if (res instanceof Error) return { ok: false, error: res.message };
      if (!res || res.error) return { ok: false, error: String((res && res.error) || "no response") };
      return { ok: true };
    } catch (e) {
      return { ok: false, error: String(e) };
    }
  }

  const uploadTrial = {
    type: jsPsychCallFunction,
    async: true,
    func: (done) => {
      jsPsych.getDisplayElement().innerHTML =
        `<div class="pk-page"><h2>Saving your responses…</h2><p>This takes a few seconds. Please keep this page open.</p></div>`;
      (async () => {
        let r;
        for (let k = 1; k <= 3; k++) {
          upload.attempts += 1;
          r = await uploadOnce();
          if (r.ok) break;
          if (k < 3) await sleep(1500 * k);
        }
        upload.ok = r.ok;
        upload.error = r.ok ? "" : r.error;
        done({ ok: upload.ok, attempts: upload.attempts, error: upload.error });
      })();
    },
    data: { task: "upload" },
  };

  const uploadFailed = {
    timeline: [{
      type: jsPsychHtmlButtonResponse,
      stimulus: () => `<div class="pk-page"><h2>We couldn't save your responses</h2>
        <p>This is usually a brief connection problem. Please check your internet connection and try again.</p>
        <p class="pk-muted">Details: ${upload.error}</p></div>`,
      choices: ["Try again", "Download my responses instead"],
      data: { task: "upload_failed" },
      on_finish: (d) => {
        if (d.response === 1) {
          upload.downloaded = true;
          jsPsych.data.get().localSave("json", filename);
        }
      },
    }],
    conditional_function: () => !upload.ok,
  };

  // Repeat upload attempts for as long as the participant chooses "Try again".
  const uploadBlock = {
    timeline: [uploadTrial, uploadFailed],
    loop_function: () => !upload.ok && !upload.downloaded,
  };

  // Without a DataPipe ID (piloting), the data file is downloaded instead.
  const pilotDownload = {
    type: jsPsychHtmlButtonResponse,
    stimulus: `<div class="pk-page"><h2>Save the data</h2><p>This copy of the study is in pilot mode (no DataPipe ID in config.js), so the data is saved as a file on this computer. Please send it to the study team.</p></div>`,
    choices: ["Download data file"],
    on_finish: () => { upload.downloaded = true; jsPsych.data.get().localSave("json", filename); },
    data: { task: "download" },
  };
  const save = CFG.datapipe_experiment_id || params.get("upload_test") ? uploadBlock : pilotDownload;

  const timeline = [
    consent, background, ...tutorial, ...comprehension,
    page(`<h2>Practice hand</h2><p>Let's try one hand. This one is just practice, and afterwards you will see the other player's cards.</p>`, "Start practice"),
    pokerTrial(S.practice, "Practice hand", true),
    page(`<h2>Part 1</h2><p>In this part you meet ${part1.length} players you have never seen play. Sometimes the regulars at the table tell you something about them.</p>
      <p>From now on, the other players' cards stay hidden after each hand. You'll see how every hand turned out, and your chip total, at the end.</p>`, "Start part 1"),
    ...part1Trials,
    page(`<h2>Part 2</h2><p>Now, before each hand, you will see the player's last few hands against other people. Use them to read how this player bets.</p>`, "Start part 2"),
    ...part2Trials,
    // Save before showing the results, so people who close the window on the
    // results page are already saved.
    feedbackForm, save, summary,
  ];

  if (simulate) {
    // Skip saving and the results page; the form plugin cannot simulate itself,
    // so forms become stand-ins with fake answers.
    const simTimeline = timeline.filter((node) => node !== save && node !== summary).map((node) =>
      node.type === jsPsychSurveyHtmlForm
        ? { type: jsPsychCallFunction, func: () => {}, data: { ...node.data, response: { simulated: true } } }
        : node);
    await jsPsych.simulate(simTimeline, "data-only");
    const data = jsPsych.data.get();
    window.SIM_DATA = data.json();
    document.body.innerHTML = `<div class="pk-page"><h2>Simulation finished</h2><p>${data.count()} rows, ${data.filter({ task: "poker" }).count()} poker trials.</p><pre id="sim-out">${data.filter({ task: "poker" }).json(true).slice(0, 1500)}</pre></div>`;
    return;
  }
  jsPsych.run(timeline);
})();
