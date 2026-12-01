// jsPsych plugin: one scenario of the study.
//
// 1. History: the opponent's earlier hands appear one row at a time (or all at
//    once with "Show all"). Each row shows the opponent's cards, the shared
//    card, what they did, and how the hand ended.
// 2. The hand: an animated deal. The opponent's cards stay face down; the
//    opponent acts in each round and the shared card is turned over.
// 3. Questions: two sliders (chance the opponent's hand is better; how often
//    the opponent bluffs), then call or fold.
// 4. Optional feedback: the opponent's cards are revealed with the chip result.
//
// The history stays on screen while the participant answers.

var jsPsychPokerTrial = (function (jspsych) {
  "use strict";

  const info = {
    name: "poker-trial",
    version: "1.0.0",
    parameters: {
      scenario: { type: jspsych.ParameterType.OBJECT, default: undefined },
      label: { type: jspsych.ParameterType.STRING, default: "" },
      feedback: { type: jspsych.ParameterType.BOOL, default: false },
      row_ms: { type: jspsych.ParameterType.INT, default: 250 },
      step_ms: { type: jspsych.ParameterType.INT, default: 700 },
    },
    data: {
      scenario_id: { type: jspsych.ParameterType.STRING },
      part: { type: jspsych.ParameterType.INT },
      condition: { type: jspsych.ParameterType.OBJECT },
      opponent_name: { type: jspsych.ParameterType.STRING },
      n_history: { type: jspsych.ParameterType.INT },
      p_better: { type: jspsych.ParameterType.FLOAT },
      bluff_rating: { type: jspsych.ParameterType.FLOAT },
      choice: { type: jspsych.ParameterType.STRING },
      outcome: { type: jspsych.ParameterType.STRING },
      chips_vs_fold: { type: jspsych.ParameterType.FLOAT },
      rt_history_ms: { type: jspsych.ParameterType.INT },
      rt_decision_ms: { type: jspsych.ParameterType.INT },
      slider_moves: { type: jspsych.ParameterType.OBJECT },
      used_show_all: { type: jspsych.ParameterType.BOOL },
      feedback_shown: { type: jspsych.ParameterType.BOOL },
    },
  };

  // Chips won by calling instead of folding: folding loses what you already
  // paid; calling wins the pot or loses the extra call (ties split the pot).
  function chipsVsFold(test, outcome, choice) {
    if (choice === "fold") return 0;
    const paid = (test.pot_before_call - test.to_call) / 2;
    return { win: test.pot_before_call, lose: -test.to_call, tie: paid }[outcome];
  }

  class PokerTrialPlugin {
    static info = info;

    constructor(jsPsych) {
      this.jsPsych = jsPsych;
    }

    trial(display_element, trial) {
      const s = trial.scenario;
      const name = s.opponent_name;
      const t = s.test;
      const api = this.jsPsych.pluginAPI;
      const start = performance.now();
      const state = { usedShowAll: false, shown: 0, historyDone: performance.now(), moves: { p: 0, bluff: 0 } };

      const storyLine = s.cover_story
        ? `<div class="pk-story">${s.cover_story}</div>`
        : s.history.length === 0
          ? `<div class="pk-story">You have never played against ${name} before.</div>`
          : "";

      const historyRows = s.history.map((h, i) => {
        const result = h.winner === "opponent" ? `${name} won` : h.winner === "other" ? `${name} lost` : "split pot";
        return `<tr class="pk-row" data-i="${i}">
          <td class="pk-num">${i + 1}</td>
          <td>${cardsHTML(h.opponent_cards, { small: true })}</td>
          <td>${cardHTML(h.shared, { small: true })}</td>
          <td>${actionPills(h.opponent_actions)}</td>
          <td class="pk-handname">${h.opponent_hand}</td>
          <td>${strengthHTML(h.opponent_strength)}</td>
          <td class="pk-result">${result}<span class="pk-muted"> vs ${h.other_hand}</span></td>
        </tr>`;
      }).join("");

      const historyHTML = s.history.length === 0 ? "" : `
        <section class="pk-history">
          <h3>${name}'s last ${s.history.length} hand${s.history.length > 1 ? "s" : ""} against other players</h3>
          <p class="pk-muted">Every hand went to a showdown, so you can see ${name}'s cards.</p>
          <table class="pk-table">
            <thead><tr><th>#</th><th>${name} had</th><th>Shared</th><th>${name} did</th><th>${name}'s hand</th><th>Strength</th><th>Result</th></tr></thead>
            <tbody>${historyRows}</tbody>
          </table>
          <div class="pk-controls"><button class="jspsych-btn pk-link" id="pk-show-all">Show all now</button></div>
        </section>`;

      display_element.innerHTML = `
        <div class="pk">
          <div class="pk-top"><span>${trial.label}</span><span id="pk-score"></span></div>
          <div class="pk-opp">${avatarHTML(name)}<div><div class="pk-name">${name}</div>${storyLine}</div></div>
          ${historyHTML}
          <div class="pk-controls"><button class="jspsych-btn" id="pk-play" ${s.history.length ? "disabled" : ""}>Play a hand against ${name}</button></div>
          <section class="pk-felt" id="pk-felt" hidden>
            <div class="pk-seat"><div class="pk-seat-label">${name}</div><div id="pk-opp-cards">${cardHTML(null, { faceDown: true })}${cardHTML(null, { faceDown: true })}</div></div>
            <div class="pk-middle">
              <div><div class="pk-seat-label">Shared card</div><div id="pk-shared">${cardHTML(null, { faceDown: true })}</div></div>
              <div class="pk-pot">Pot <span id="pk-pot">2</span></div>
            </div>
            <div class="pk-seat"><div class="pk-seat-label">You</div><div id="pk-my-cards"></div><div class="pk-myhand" id="pk-myhand"></div></div>
            <ol class="pk-log" id="pk-log"></ol>
          </section>
          <section class="pk-questions" id="pk-questions" hidden>
            <label class="pk-q">How likely is it that ${name}'s hand is <b>better than yours</b>?
              <div class="pk-slider-row"><span class="pk-muted">0%</span><input type="range" min="0" max="100" step="1" value="50" id="pk-p" class="pk-untouched"><span class="pk-muted">100%</span><output id="pk-p-out">move the slider</output></div>
            </label>
            <label class="pk-q">When ${name} has a weak hand, how often do you think ${name} <b>bets anyway (bluffs)</b>?
              <div class="pk-slider-row"><span class="pk-muted">never</span><input type="range" min="0" max="100" step="1" value="50" id="pk-b" class="pk-untouched"><span class="pk-muted">always</span><output id="pk-b-out">move the slider</output></div>
            </label>
            <div class="pk-decide">
              <span>${name} bet ${t.to_call}. The pot is ${t.pot_before_call}.</span>
              <button class="jspsych-btn pk-call" id="pk-call">Call ${t.to_call}</button>
              <button class="jspsych-btn pk-fold" id="pk-fold">Fold</button>
            </div>
            <div class="pk-error" id="pk-error" role="alert"></div>
          </section>
          <section class="pk-feedback" id="pk-feedback" hidden></section>
        </div>`;

      const $ = (id) => display_element.querySelector("#" + id);
      const rows = [...display_element.querySelectorAll(".pk-row")];
      const playBtn = $("pk-play");

      // --- 1. history reveal ---------------------------------------------------
      const revealNext = () => {
        if (state.shown >= rows.length) return;
        rows[state.shown].classList.add("pk-row-in");
        state.shown += 1;
        if (state.shown === rows.length) finishHistory();
        else api.setTimeout(revealNext, trial.row_ms);
      };
      const finishHistory = () => {
        rows.forEach((r) => r.classList.add("pk-row-in"));
        state.shown = rows.length;
        playBtn.disabled = false;
        const showAll = $("pk-show-all");
        if (showAll) showAll.hidden = true;
      };
      if (rows.length) {
        $("pk-show-all").addEventListener("click", () => { state.usedShowAll = true; finishHistory(); });
        api.setTimeout(revealNext, trial.row_ms);
      }

      // --- 2. the deal -----------------------------------------------------------
      let pot = 2;
      const log = (text) => { $("pk-log").insertAdjacentHTML("beforeend", `<li>${text}</li>`); };
      const setPot = (p) => { pot = p; $("pk-pot").textContent = p; };

      playBtn.addEventListener("click", () => {
        state.historyDone = performance.now();
        playBtn.hidden = true;
        $("pk-felt").hidden = false;
        const steps = [
          () => { $("pk-my-cards").innerHTML = cardsHTML(t.own_cards); log(`You and ${name} each put 1 chip in. You are dealt two cards.`); },
          () => {
            if (t.opponent_actions[0] === "bet") { setPot(pot + 2); log(`<b>${name} bets 2.</b>`); }
            else log(`${name} checks.`);
          },
          () => {
            if (t.opponent_actions[0] === "bet") { setPot(pot + 2); log("You call."); }
            else log("You check.");
          },
          () => {
            $("pk-shared").innerHTML = cardHTML(t.shared, {});
            $("pk-shared").firstChild.classList.add("pk-flip");
            $("pk-myhand").innerHTML = `Your hand: ${t.own_hand}<br>${strengthHTML(t.own_strength, true)}`;
            log(`The shared card is turned over. You have ${t.own_hand}, which beats ${Math.round(t.own_strength * 100)}% of hands.`);
          },
          () => {
            if (t.opponent_actions[1] === "bet") { setPot(pot + 4); log(`<b>${name} bets 4.</b>`); }
            else log(`${name} checks.`);
          },
          () => { $("pk-questions").hidden = false; state.questionsShown = performance.now(); $("pk-questions").scrollIntoView({ behavior: "smooth", block: "nearest" }); },
        ];
        steps.forEach((fn, i) => api.setTimeout(fn, i * trial.step_ms));
      });

      // --- 3. questions ------------------------------------------------------------
      const touched = { p: false, b: false };
      const bindSlider = (key, id, outId, suffix) => {
        const el = $(id);
        el.addEventListener("input", () => {
          touched[key] = true;
          state.moves[key === "p" ? "p" : "bluff"] += 1;
          el.classList.remove("pk-untouched");
          $(outId).textContent = el.value + suffix;
          $("pk-error").textContent = "";
        });
      };
      bindSlider("p", "pk-p", "pk-p-out", "%");
      bindSlider("b", "pk-b", "pk-b-out", "% of the time");

      const decide = (choice) => {
        if (!touched.p || !touched.b) {
          $("pk-error").textContent = "Move both sliders first, even if you keep them near the middle.";
          return;
        }
        const now = performance.now();
        const chips = chipsVsFold(t, s.answer.observer_outcome, choice);
        const data = {
          scenario_id: s.id,
          part: s.part,
          condition: s.condition,
          opponent_name: name,
          n_history: s.history.length,
          p_better: Number($("pk-p").value) / 100,
          bluff_rating: Number($("pk-b").value) / 100,
          choice,
          outcome: s.answer.observer_outcome,
          chips_vs_fold: chips,
          rt_history_ms: Math.round(state.historyDone - start),
          rt_decision_ms: Math.round(now - state.questionsShown),
          slider_moves: state.moves,
          used_show_all: state.usedShowAll,
          feedback_shown: trial.feedback,
        };
        display_element.querySelectorAll("#pk-questions input, #pk-questions button").forEach((el) => { el.disabled = true; });
        if (!trial.feedback) {
          this.jsPsych.finishTrial(data);
          return;
        }
        $("pk-opp-cards").innerHTML = cardsHTML(s.answer.opponent_cards);
        [...$("pk-opp-cards").children].forEach((c) => c.classList.add("pk-flip"));
        const verdict = { win: "Your hand was better.", lose: `${name}'s hand was better.`, tie: "It was a tie." }[s.answer.observer_outcome];
        const money = choice === "fold"
          ? "You folded, so you gave up the chips you had already put in."
          : chips > 0 ? `Calling won you ${chips} more chips than folding would have.`
          : chips < 0 ? `Calling cost you ${-chips} more chips than folding would have.`
          : "Calling and folding would have come out the same.";
        $("pk-feedback").hidden = false;
        $("pk-feedback").innerHTML = `<p><b>${name} had ${s.answer.opponent_hand}.</b> ${verdict} ${money}</p>
          <button class="jspsych-btn" id="pk-next">Continue</button>`;
        $("pk-next").addEventListener("click", () => this.jsPsych.finishTrial(data));
      };
      $("pk-call").addEventListener("click", () => decide("call"));
      $("pk-fold").addEventListener("click", () => decide("fold"));
    }

    // Data-only simulation for testing the pipeline: random but valid responses.
    simulate(trial, simulation_mode, simulation_options, load_callback) {
      const s = trial.scenario;
      const r = this.jsPsych.randomization;
      const choice = Math.random() < 0.5 ? "call" : "fold";
      const defaults = {
        scenario_id: s.id, part: s.part, condition: s.condition, opponent_name: s.opponent_name,
        n_history: s.history.length, p_better: Math.round(Math.random() * 100) / 100,
        bluff_rating: Math.round(Math.random() * 100) / 100, choice,
        outcome: s.answer.observer_outcome, chips_vs_fold: chipsVsFold(s.test, s.answer.observer_outcome, choice),
        rt_history_ms: r.sampleExGaussian(8000, 1500, 1 / 2000, true),
        rt_decision_ms: r.sampleExGaussian(6000, 1000, 1 / 1500, true),
        slider_moves: { p: 3, bluff: 3 }, used_show_all: false, feedback_shown: trial.feedback,
      };
      const data = this.jsPsych.pluginAPI.mergeSimulationData(defaults, simulation_options);
      this.jsPsych.finishTrial(data);
    }
  }

  return PokerTrialPlugin;
})(jsPsychModule);
