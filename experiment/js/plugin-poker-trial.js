// jsPsych plugin: one scenario of the study.
//
// 1. History: the opponent's earlier hands appear one row at a time (or all at
//    once with "Show all"). Each row shows the opponent's cards, the shared
//    card, what they did, the hand's strength after the shared card, and how
//    the hand ended.
// 2. The hand: an animated deal. The opponent's cards stay face down; the
//    opponent bets in round 1 (you call), the shared card is turned over, and
//    the opponent either bets again or checks.
// 3. Questions: two 1-10 ratings (how likely you are to win; how often the
//    opponent bluffs), then a decision: call or fold after a bet, check or bet
//    after a check.
// 4. Optional feedback: the opponent's cards are revealed with the chip result.
//
// The history stays on screen while the participant answers.

var jsPsychPokerTrial = (function (jspsych) {
  "use strict";

  const info = {
    name: "poker-trial",
    version: "2.0.0",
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
      decision_type: { type: jspsych.ParameterType.STRING },
      win_rating: { type: jspsych.ParameterType.INT },
      bluff_rating: { type: jspsych.ParameterType.INT },
      p_win: { type: jspsych.ParameterType.FLOAT },
      p_bluff: { type: jspsych.ParameterType.FLOAT },
      choice: { type: jspsych.ParameterType.STRING },
      outcome: { type: jspsych.ParameterType.STRING },
      chips: { type: jspsych.ParameterType.FLOAT },
      rt_history_ms: { type: jspsych.ParameterType.INT },
      rt_decision_ms: { type: jspsych.ParameterType.INT },
      slider_moves: { type: jspsych.ParameterType.OBJECT },
      used_show_all: { type: jspsych.ParameterType.BOOL },
      feedback_shown: { type: jspsych.ParameterType.BOOL },
    },
  };

  // Net chips won or lost on the hand (relative to before the ante).
  // At a showdown with equal stakes the winner takes the loser's stake.
  function netChips(test, answer, choice) {
    const showdown = (stake) => ({ win: stake, lose: -stake, tie: 0 })[answer.observer_outcome];
    if (choice === "fold") return -test.my_paid;
    if (choice === "call") return showdown(test.opp_paid);
    if (choice === "check") return showdown(test.my_paid);
    // choice === "bet" after a check: the opponent calls or folds (see the answer).
    return answer.opponent_calls_bet ? showdown(test.my_paid + 4) : test.opp_paid;
  }

  // A 1-10 rating maps to a probability in [0, 1] for comparison with the models.
  const toProb = (rating) => (rating - 1) / 9;

  class PokerTrialPlugin {
    static info = info;

    constructor(jsPsych) {
      this.jsPsych = jsPsych;
    }

    trial(display_element, trial) {
      const s = trial.scenario;
      const name = s.opponent_name;
      const t = s.test;
      const facingBet = t.decision === "call_fold";
      const api = this.jsPsych.pluginAPI;
      const start = performance.now();
      const state = { usedShowAll: false, shown: 0, historyDone: performance.now(), moves: { win: 0, bluff: 0 } };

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
            <thead><tr><th>#</th><th>${name} had</th><th>Shared</th><th>${name} did</th><th>${name}'s hand</th><th>Strength after shared card</th><th>Result</th></tr></thead>
            <tbody>${historyRows}</tbody>
          </table>
          <div class="pk-controls"><button class="jspsych-btn pk-link" id="pk-show-all">Show all now</button></div>
        </section>`;

      const decisionHTML = facingBet
        ? `<span>${name} bet ${t.to_call}. The pot is ${t.pot}.</span>
           <button class="jspsych-btn pk-call" id="pk-a" data-choice="call">Call ${t.to_call}</button>
           <button class="jspsych-btn pk-fold" id="pk-b-btn" data-choice="fold">Fold</button>`
        : `<span>${name} checked. The pot is ${t.pot}.</span>
           <button class="jspsych-btn pk-call" id="pk-a" data-choice="check">Check</button>
           <button class="jspsych-btn pk-fold" id="pk-b-btn" data-choice="bet">Bet 4</button>`;

      const scale = (id, low, high) => `
        <div class="pk-slider-row"><span class="pk-muted pk-end">1 ${low}</span>
          <input type="range" min="1" max="10" step="1" value="5" id="${id}" class="pk-untouched" list="pk-ticks">
          <span class="pk-muted pk-end">10 ${high}</span><output id="${id}-out">move the slider</output></div>`;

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
            <datalist id="pk-ticks">${[1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map((v) => `<option value="${v}"></option>`).join("")}</datalist>
            <label class="pk-q">How likely is it that <b>you will win this hand</b>?
              ${scale("pk-win", "= very unlikely", "= very likely")}
            </label>
            <label class="pk-q">When ${name} has a weak hand, how often do you think ${name} <b>bets anyway (bluffs)</b>?
              ${scale("pk-bluff", "= never", "= always")}
            </label>
            <div class="pk-decide">${decisionHTML}</div>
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
            log(`The shared card is turned over. You have ${t.own_hand}, which beats ${strengthPct(t.own_strength)}% of hands.`);
          },
          () => {
            if (t.opponent_actions[1] === "bet") { setPot(pot + 4); log(`<b>${name} bets 4.</b>`); }
            else log(`<b>${name} checks.</b>`);
          },
          () => { $("pk-questions").hidden = false; state.questionsShown = performance.now(); $("pk-questions").scrollIntoView({ behavior: "smooth", block: "nearest" }); },
        ];
        steps.forEach((fn, i) => api.setTimeout(fn, i * trial.step_ms));
      });

      // --- 3. questions ------------------------------------------------------------
      const touched = { win: false, bluff: false };
      const bindSlider = (key, id) => {
        const el = $(id);
        el.addEventListener("input", () => {
          touched[key] = true;
          state.moves[key] += 1;
          el.classList.remove("pk-untouched");
          $(id + "-out").textContent = `${el.value} / 10`;
          $("pk-error").textContent = "";
        });
      };
      bindSlider("win", "pk-win");
      bindSlider("bluff", "pk-bluff");

      const decide = (choice) => {
        if (!touched.win || !touched.bluff) {
          $("pk-error").textContent = "Move both sliders first, even if you keep them near the middle.";
          return;
        }
        const now = performance.now();
        const chips = netChips(t, s.answer, choice);
        const win = Number($("pk-win").value);
        const bluff = Number($("pk-bluff").value);
        const data = {
          scenario_id: s.id,
          part: s.part,
          condition: s.condition,
          opponent_name: name,
          n_history: s.history.length,
          decision_type: t.decision,
          win_rating: win,
          bluff_rating: bluff,
          p_win: toProb(win),
          p_bluff: toProb(bluff),
          choice,
          outcome: s.answer.observer_outcome,
          chips,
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
        $("pk-feedback").hidden = false;
        $("pk-feedback").innerHTML = `<p>${feedbackText(name, s.answer, choice, chips)}</p>
          <button class="jspsych-btn" id="pk-next">Continue</button>`;
        $("pk-next").addEventListener("click", () => this.jsPsych.finishTrial(data));
      };
      $("pk-a").addEventListener("click", (e) => decide(e.currentTarget.dataset.choice));
      $("pk-b-btn").addEventListener("click", (e) => decide(e.currentTarget.dataset.choice));
    }

    // Data-only simulation for testing the pipeline: random but valid responses.
    simulate(trial, simulation_mode, simulation_options, load_callback) {
      const s = trial.scenario;
      const r = this.jsPsych.randomization;
      const options = s.test.decision === "call_fold" ? ["call", "fold"] : ["check", "bet"];
      const choice = options[Math.floor(Math.random() * 2)];
      const win = 1 + Math.floor(Math.random() * 10);
      const bluff = 1 + Math.floor(Math.random() * 10);
      const defaults = {
        scenario_id: s.id, part: s.part, condition: s.condition, opponent_name: s.opponent_name,
        n_history: s.history.length, decision_type: s.test.decision,
        win_rating: win, bluff_rating: bluff, p_win: toProb(win), p_bluff: toProb(bluff), choice,
        outcome: s.answer.observer_outcome, chips: netChips(s.test, s.answer, choice),
        rt_history_ms: r.sampleExGaussian(8000, 1500, 1 / 2000, true),
        rt_decision_ms: r.sampleExGaussian(6000, 1000, 1 / 1500, true),
        slider_moves: { win: 3, bluff: 3 }, used_show_all: false, feedback_shown: trial.feedback,
      };
      const data = this.jsPsych.pluginAPI.mergeSimulationData(defaults, simulation_options);
      this.jsPsych.finishTrial(data);
    }
  }

  function feedbackText(name, answer, choice, chips) {
    const had = `<b>${name} had ${answer.opponent_hand}.</b>`;
    const result = chips > 0 ? `You won ${chips} chips.` : chips < 0 ? `You lost ${-chips} chips.` : "You broke even.";
    if (choice === "fold") return `${had} You folded. ${result}`;
    if (choice === "bet" && !answer.opponent_calls_bet) return `${had} ${name} folded to your bet. ${result}`;
    const verdict = { win: "Your hand was better.", lose: `${name}'s hand was better.`, tie: "It was a tie." }[answer.observer_outcome];
    return `${had} ${verdict} ${result}`;
  }

  return PokerTrialPlugin;
})(jsPsychModule);
