"""Two-round three-card poker (a richer variant of Leduc Hold'em).

Each player antes 1 and gets two private cards. Round 1 is a betting round
with bet size 2, then one shared card is revealed, then round 2 has bet size 4.
Player 0 acts first in both rounds. Facing a check a player may check or bet;
facing a bet they may fold or call. There are no re-raises. If nobody folds,
each player's hand is their two cards plus the shared card.

Returns are net chips relative to before the ante, so they always sum to zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .evaluator import score

CHECK, BET, CALL, FOLD = "check", "bet", "call", "fold"
ANTE = 1
BET_SIZES = (2, 4)

# Complete action sequences for one betting round, and who folded (if anyone).
_ROUND_END = {
    (CHECK, CHECK): None,
    (BET, CALL): None,
    (CHECK, BET, CALL): None,
    (BET, FOLD): 1,
    (CHECK, BET, FOLD): 0,
}


@dataclass(frozen=True)
class Deal:
    private: tuple[tuple[int, int], tuple[int, int]]
    shared: int

    def __post_init__(self):
        all_cards = [*self.private[0], *self.private[1], self.shared]
        if len(set(all_cards)) != 5 or not all(0 <= c < 52 for c in all_cards):
            raise ValueError(f"invalid deal: {all_cards}")


def deal(rng: np.random.Generator) -> Deal:
    c = rng.choice(52, size=5, replace=False).tolist()
    return Deal(private=((c[0], c[1]), (c[2], c[3])), shared=c[4])


def legal_round_actions(round_actions: tuple[str, ...]) -> tuple[str, ...]:
    if round_actions == ():
        return (CHECK, BET)
    if round_actions == (CHECK,):
        return (CHECK, BET)
    if round_actions in ((BET,), (CHECK, BET)):
        return (FOLD, CALL)
    return ()


@dataclass(frozen=True)
class Observation:
    """Everything one player is allowed to see. Never contains the opponent's
    cards unless the hand ended in a showdown."""

    player: int
    private: tuple[int, int]
    shared: int | None
    history: tuple[tuple[str, ...], ...]
    contributions: tuple[int, int]
    legal_actions: tuple[str, ...]
    opponent_private: tuple[int, int] | None = None


@dataclass(frozen=True)
class State:
    deal: Deal
    history: tuple[tuple[str, ...], ...] = field(default=((),))

    @property
    def round(self) -> int:
        return len(self.history) - 1

    @property
    def folded(self) -> int | None:
        for actions in self.history:
            if actions in _ROUND_END and _ROUND_END[actions] is not None:
                return _ROUND_END[actions]
        return None

    @property
    def is_terminal(self) -> bool:
        if self.folded is not None:
            return True
        return self.round == 1 and self.history[-1] in _ROUND_END

    @property
    def is_showdown(self) -> bool:
        return self.is_terminal and self.folded is None

    @property
    def current_player(self) -> int | None:
        if self.is_terminal:
            return None
        return len(self.history[-1]) % 2

    def legal_actions(self) -> tuple[str, ...]:
        if self.is_terminal:
            return ()
        return legal_round_actions(self.history[-1])

    def apply(self, action: str) -> State:
        if action not in self.legal_actions():
            raise ValueError(f"illegal action {action!r} after {self.history}")
        current = self.history[-1] + (action,)
        history = self.history[:-1] + (current,)
        if current in _ROUND_END and _ROUND_END[current] is None and self.round == 0:
            history = history + ((),)
        return State(self.deal, history)

    def contributions(self) -> tuple[int, int]:
        paid = [ANTE, ANTE]
        for r, actions in enumerate(self.history):
            for i, action in enumerate(actions):
                if action in (BET, CALL):
                    paid[i % 2] += BET_SIZES[r]
        return paid[0], paid[1]

    def returns(self) -> tuple[int, int]:
        if not self.is_terminal:
            raise ValueError("hand is not over")
        paid = self.contributions()
        pot = paid[0] + paid[1]
        if self.folded is not None:
            winner = 1 - self.folded
            shares = [0, 0]
            shares[winner] = pot
        else:
            s0 = score(*self.deal.private[0], self.deal.shared)
            s1 = score(*self.deal.private[1], self.deal.shared)
            shares = [pot, 0] if s0 > s1 else [0, pot] if s1 > s0 else [pot / 2, pot / 2]
        return shares[0] - paid[0], shares[1] - paid[1]

    def observation(self, player: int) -> Observation:
        shared_visible = self.round == 1
        return Observation(
            player=player,
            private=self.deal.private[player],
            shared=self.deal.shared if shared_visible else None,
            history=self.history,
            contributions=self.contributions(),
            legal_actions=self.legal_actions() if self.current_player == player else (),
            opponent_private=self.deal.private[1 - player] if self.is_showdown else None,
        )


def all_action_sequences() -> list[tuple[tuple[str, ...], ...]]:
    """Every complete betting history (independent of the cards)."""
    out = []

    def walk(state: State):
        if state.is_terminal:
            out.append(state.history)
            return
        for a in state.legal_actions():
            walk(state.apply(a))

    walk(State(Deal(((0, 1), (2, 3)), 4)))
    return out
