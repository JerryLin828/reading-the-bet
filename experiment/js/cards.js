// Card and avatar rendering shared by the poker trial and the tutorial.
// Cards are strings like "Kh": rank (2-9, T, J, Q, K, A) then suit (c, d, h, s).

const SUIT_SYMBOL = { c: "♣", d: "♦", h: "♥", s: "♠" };
const RANK_LABEL = { T: "10" };

function cardHTML(card, opts = {}) {
  const size = opts.small ? " pk-card-small" : "";
  if (!card || opts.faceDown) {
    return `<span class="pk-card pk-card-back${size}" aria-label="face-down card"></span>`;
  }
  const rank = RANK_LABEL[card[0]] || card[0];
  const suit = card[1];
  const red = suit === "h" || suit === "d" ? " pk-red" : "";
  return `<span class="pk-card${size}${red}" aria-label="${rank} of ${suitName(suit)}">` +
    `<span class="pk-rank">${rank}</span><span class="pk-suit">${SUIT_SYMBOL[suit]}</span></span>`;
}

function cardsHTML(cards, opts = {}) {
  return cards.map((c) => cardHTML(c, opts)).join("");
}

function suitName(s) {
  return { c: "clubs", d: "diamonds", h: "hearts", s: "spades" }[s];
}

// A stable, muted color per opponent name, so each opponent is recognizable.
const AVATAR_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#c98500", "#d55181", "#6250d6", "#008300", "#e34948"];

function avatarHTML(name) {
  let h = 0;
  for (const ch of name) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  const color = AVATAR_COLORS[h % AVATAR_COLORS.length];
  return `<span class="pk-avatar" style="background:${color}">${name[0]}</span>`;
}

// Hand strength after the shared card: the share of possible hands it beats,
// as a small bar plus "beats X%".
function strengthPct(strength) {
  return Math.round(strength * 100);
}

function strengthHTML(strength, onFelt = false) {
  const pct = strengthPct(strength);
  return `<span class="pk-str${onFelt ? " pk-str-felt" : ""}" title="beats ${pct}% of possible hands">` +
    `<span class="pk-str-track"><span class="pk-str-bar" style="width:${pct}%"></span></span>` +
    `<span class="pk-str-label">beats ${pct}%</span></span>`;
}

function actionPills(actions) {
  return actions
    .map((a) => `<span class="pk-pill ${a === "bet" ? "pk-pill-bet" : "pk-pill-check"}">${a}</span>`)
    .join("");
}
