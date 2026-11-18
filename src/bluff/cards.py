"""Cards are ints 0..51: rank = card // 4 + 2 (2..14, ace = 14), suit = card % 4."""

RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = "cdhs"
DECK = tuple(range(52))


def rank(card: int) -> int:
    return card // 4 + 2


def suit(card: int) -> int:
    return card % 4


def card_from_str(s: str) -> int:
    """'Ah' -> card int. Rank first, then suit (c, d, h, s)."""
    return (RANK_CHARS.index(s[0].upper()) * 4) + SUIT_CHARS.index(s[1].lower())


def card_to_str(card: int) -> str:
    return RANK_CHARS[rank(card) - 2] + SUIT_CHARS[suit(card)]


def cards(s: str) -> tuple[int, ...]:
    """'Ah Kd' -> (card, card)."""
    return tuple(card_from_str(t) for t in s.split())
