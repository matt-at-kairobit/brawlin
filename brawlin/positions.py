"""Where each character stands in a fight.

    slots = arrange(state.board.values(), catalog)   # card id -> slot, 0 to 6

Slots 0 to 3 are the front row and attack first, in that order; 4 to 6 are the back row,
which is only attacked once the front is gone, or by characters that fly. The rules are
our own player's: see docs/positions.md.
"""

from collections.abc import Iterable, Mapping, Sequence
from itertools import permutations

from .catalog import SUBTYPES, CardParams
from .evaluate import SUPPORTED, Aura, _tribe, plain_text, support
from .protocol import Card

FRONT, BACK = range(4), range(4, 7)
# Works only while it lives, so it hides behind the others.
FRAGILE = {"Darkwood Creeper"}
# Points for a Support whose text has no plain bonus, for each character it helps.
OTHER_SUPPORT = {"Riverwish Mermaid": 4, "Heartwood Guardian": 4}
DOUBLE_SLAY = "Baba Yaga"
SLAY_POINTS = 6


class _Unit:
    def __init__(self, card: Card, params: CardParams):
        self.card, self.params, self.id = card, params, card.id
        kinds = params.subtypes
        if card.subtypes is not None:  # something changed its tribes
            kinds = [SUBTYPES.get(kind) for kind in card.subtypes]
        self.tribes = frozenset(kinds)
        self.attack = card.attack
        self.bonus = support(params.text) if self.has("Support") else None

    def has(self, keyword: str) -> bool:
        return keyword in self.params.keywords

    def helps(self, other: "_Unit") -> float:
        """What its Support is worth to a character in front of it."""
        if other is self or not self.has("Support"):
            return 0.0
        if self.bonus is None:
            word = plain_text(self.params.text).partition("Support:")[0].split()
            only = Aura(True, _tribe(word[-1]) if word else None, 0, 0)
            points = OTHER_SUPPORT.get(self.params.name, 1)
            return points if only.tribe is None or only.helps(other) else 0.0
        points = self.bonus.attack + self.bonus.health if self.bonus.helps(other) else 0
        if self.params.name == DOUBLE_SLAY and other.has("Slay"):
            points += SLAY_POINTS
        return points


def arrange(cards: Iterable[Card], catalog: Mapping[int, CardParams]) -> dict[str, int]:
    """The slot for each of these characters, by card id."""
    units = [_Unit(c, catalog[c.template]) for c in cards if c.template in catalog]
    units.sort(key=lambda unit: unit.card.slot)  # who is equal stays in order
    _forget_supports(units)
    back = _sheltered(units)
    front = sorted((u for u in units if u not in back), key=_turn)
    if not front and back:  # someone has to
        front = [max(back, key=lambda u: (not u.has("Support"), u.card.health))]
        back.remove(front[0])
    room = len(BACK) - len(back)
    too_many = len(front) - len(FRONT)
    # One that slays is better off behind the others than second or third in front.
    slayers = [u for u in front[1:] if u.has("Slay") and not u.has("Flying")]
    for unit in slayers[: max(too_many, 1) if room else 0]:
        front.remove(unit)
        back.append(unit)
    back += front[len(FRONT) :]
    del front[len(FRONT) :]
    slots = {unit.id: slot for slot, unit in enumerate(front)}
    return slots | _behind(back, front)


def _forget_supports(units: Sequence[_Unit]) -> None:
    """Attack without what it gets from its place now, which may change."""
    at = {unit.card.slot: unit for unit in units}
    for slot, covered in SUPPORTED.items():
        giver = at.get(slot)
        if giver and giver.bonus:
            for unit in filter(None, map(at.get, covered)):
                if giver.bonus.helps(unit):
                    unit.attack -= giver.bonus.attack


def _sheltered(units: Sequence[_Unit]) -> list[_Unit]:
    """Who has a claim to the back row, the best claims first."""

    def claim(unit: _Unit) -> tuple[int, float]:
        others = [u for u in units if u is not unit and not u.has("Support")]
        worth = sum(sorted(map(unit.helps, others), reverse=True)[:2])
        if worth:
            return 3, worth
        if unit.params.name in FRAGILE:
            return 2, unit.attack
        if unit.has("Ranged") and not unit.has("Flying"):
            return 1, unit.attack
        return 0, 0

    # Between equals, whoever is there already: moving takes time.
    claims = [((*claim(unit), unit.card.slot in BACK), unit) for unit in units]
    claims = [(rank, unit) for rank, unit in claims if rank[0]]
    claims.sort(key=lambda pair: pair[0], reverse=True)
    return [unit for _, unit in claims[: len(BACK)]]


def _turn(unit: _Unit) -> tuple[int, int]:
    """The order in the front row: who attacks first."""
    for place, keyword in enumerate(("Flying", "Ranged", "Slay")):
        if unit.has(keyword):
            return place, -unit.attack
    return 3, -unit.attack


def _behind(back: Sequence[_Unit], front: Sequence[_Unit]) -> dict[str, int]:
    """Supports where they help most, and otherwise those that slay attack first."""

    def worth(slots: Sequence[int]) -> tuple:
        helped = early = 0.0
        stay = 0
        for unit, slot in zip(back, slots, strict=True):
            helped += sum(unit.helps(front[s]) for s in SUPPORTED[slot] if s < len(front))
            wish = 2 if unit.has("Slay") else 1 if unit.has("Ranged") else 0
            early += (100 * wish + min(unit.attack, 99)) * (BACK[-1] - slot)
            stay += unit.card.slot == slot
        return helped, early, stay

    best = max(permutations(BACK, len(back)), key=worth)
    return {unit.id: slot for unit, slot in zip(back, best, strict=True)}
