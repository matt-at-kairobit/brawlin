"""How strong a card is, and how much it would add to a board.

    rate = Evaluator(catalog)
    rate.board(state.board.values())     # strength of what we have
    rate.gain(card, state)               # what a character or treasure would add
    rate.spell_gain(card, state)         # what a spell would add, if it can tell
    rate.long_term(card, state)          # how good a buy it is beyond the next fight

Strength is measured in points of attack plus health. The catalog has no numbers
for abilities, only text, so a card whose stats are low for its level is assumed to
have an ability that makes up for it. The weights come from fights in our own game
recordings: see docs/evaluation.md for how well that works and what it misses.

Long-term value is a separate number on its own scale: do not add it to strength.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import cache
from math import sqrt

from .catalog import SUBTYPES, CardParams
from .protocol import Card, Zone
from .state import GameState

BOARD_SIZE = 7
SUPPORTED = {4: (0, 1), 5: (1, 2), 6: (2, 3)}  # back row slot -> slots in front
# Attack plus health that a character of each level is expected to have.
PAR = {2: 3, 3: 5, 4: 10, 5: 20, 6: 32}
# Points for each point a card is below par, by what its ability does.
ABILITY = 2.4  # helps in a fight
IDLE = 1.2  # would, but needs a tribe that is not on the board
ECONOMY = 0.1  # gold, the shop or the hand: no help in this fight
SUMMON = 1.4  # for each point a card's summons would score by their own stats
RANGED = 0.9  # extra points for each point of attack
TREASURE_LEVEL = 0.023  # of the board's strength, for each treasure level
BRAWL_ONLY = 0.3  # worth of a bonus that lasts one fight. A guess, not measured.

# Long-term value of a purchase. The weights describe which cards our player bought.
LEVEL = 1.3  # for each level
COST = -1.1  # for each gold
PAIR = 2.5
TRIPLE = 4.8
TRIBE = 0.27  # for each character of its largest tribe on our board
QUEST = 3.8  # in round 0, shrinking to nothing in QUEST_ENDS
QUEST_ENDS = 16
GOLD = 0.8  # gives gold or makes something cheaper
LOST = -0.6  # gone for good when it dies

_TRIBES = [name for name in SUBTYPES.values() if name not in ("Neutral", "None")]
_ECONOMY = re.compile(r"\b(gold|shop|hand|buy|costs?|treasure|sell)\b", re.I)
_GOLD = re.compile(r"\+\d+ Gold|\bfor \d+ Gold|\bcosts? ", re.I)
# Bonuses that already show in the card's own stats.
_SHOWN = re.compile(r"for each (?:Treasure|spell)|^I have (?:double )?the Attack")
_COUNTS = {"a": 1, "an": 1, "two": 2, "three": 3}
_SUMMONED = re.compile(rf"\b[Ss]ummons? ({'|'.join(_COUNTS)}) (\d+)/(\d+)")
_BONUS = r"\+(\d+)(?:/\+(\d+)| (Attack|Health))"
# In brackets it is a reminder of what another card does.
_AURA = re.compile(
    rf"(?<!\()\bYour (other )?(?:(\w+?) )??(?:characters )?have {_BONUS}"
    r"(?=\.|$| and are)"
)
_GIVE_ONE = re.compile(rf"\bGive an? (?:(\w+) )??(?:character )?{_BONUS} (permanently|this brawl)")
_GIVE_ALL = re.compile(rf"\bGive your characters {_BONUS} (permanently|this brawl)")


_SUPPORT = re.compile(rf"(?:\b(\w+) )?\bSupport: {_BONUS}")


@dataclass(frozen=True)
class Unit:
    """A character as it stands, with the bonuses it already has.

    The server includes bonuses from treasures, the hero, supports and other
    characters in the stats it sends, for shop cards too where they apply.
    """

    params: CardParams
    attack: int
    health: int
    tribes: frozenset[str]
    slot: int | None = None  # on our board


@dataclass(frozen=True)
class Aura:
    """A constant bonus to our characters."""

    others_only: bool
    tribe: str | None  # None for everyone
    attack: int
    health: int

    def helps(self, unit: Unit) -> bool:
        return self.tribe is None or self.tribe in unit.tribes


def _bonus(first: str, second: str | None, only: str | None) -> tuple[int, int]:
    if only:
        return (int(first), 0) if only == "Attack" else (0, int(first))
    return int(first), int(second)


def _tribe(word: str | None) -> str | None:
    """The tribe a word means: "Dwarves" and "Dwarf" are both Dwarf."""
    if not word:
        return None
    single = "Dwarf" if word == "Dwarves" else word.removesuffix("s")
    return single if single in _TRIBES else word


@cache
def _text(raw: str) -> str:
    return re.sub(r"<[^>]*>", "", raw)


@cache
def aura(raw: str) -> Aura | None:
    """The constant bonus a card's text gives, if it is a plain one."""
    found = _AURA.search(_text(raw))
    if not found:
        return None
    tribe = _tribe(found[2])
    if tribe is not None and tribe not in _TRIBES:
        return None  # "Your first character has...", "Your Upgraded characters..."
    return Aura(bool(found[1]), tribe, *_bonus(*found.group(3, 4, 5)))


@cache
def support(raw: str) -> Aura | None:
    """The bonus a card in the back row gives to those in front of it."""
    found = _SUPPORT.search(_text(raw))
    if not found:
        return None
    return Aura(True, _tribe(found[1]), *_bonus(*found.group(2, 3, 4)))


@cache
def tribes_needed(raw: str) -> frozenset[str]:
    """Tribes a card's text mentions."""
    words = {_tribe(word) for word in re.findall(r"[A-Z]\w+", _text(raw))}
    return frozenset(words & set(_TRIBES))


@cache
def summons(raw: str) -> float:
    """Points for the stats of the characters a card's text says it summons."""
    found = _SUMMONED.findall(_text(raw))
    return sum(_COUNTS[n] * _points(int(a), int(h)) for n, a, h in found)


def _points(attack: int, health: int) -> float:
    """Attack without health, or the reverse, is worth little."""
    return 2 * sqrt(attack * health)


class Evaluator:
    def __init__(self, catalog: dict[int, CardParams]):
        self.catalog = catalog

    def unit(self, card: Card) -> Unit:
        params = self.catalog[card.template]
        changed = card.subtypes  # set when something changed the card's tribes
        tribes = params.subtypes if changed is None else map(SUBTYPES.get, changed)
        health = max(card.health - card.damage, 0)
        slot = card.slot if card.zone == Zone.CHARACTER else None
        return Unit(params, max(card.attack, 0), health, frozenset(tribes), slot)

    def board(self, cards: Iterable[Card]) -> float:
        """Strength of these characters together. Positions are not considered."""
        return self._strength(self._units(cards))

    def character(self, unit: Unit, others: Iterable[Unit] = ()) -> float:
        """Strength of one character next to these others."""
        points = _points(unit.attack, unit.health)
        if "Ranged" in unit.params.keywords:
            points += RANGED * unit.attack
        return points + self._ability(unit, others)

    def gain(self, card: Card, state: GameState) -> float:
        """Strength a character or treasure adds to our board.

        On a full board a character has to replace the one we miss the least, so
        this can be below zero. A character with Support is assumed to get a good
        place behind two others. Triples are not considered.
        """
        params = self.catalog[card.template]
        units = self._units(state.board.values())
        before = self._strength(units)
        if params.type == "Treasure":
            after = self._strength(_apply(units, aura(params.text)))
            return after - before + TREASURE_LEVEL * params.level * before
        if params.type != "Character":
            raise ValueError(f"gain does not cover a {params.type}")
        new = self.unit(card)
        rest = [units]
        if len(units) >= BOARD_SIZE:
            rest = [_without(units, i) for i in range(len(units))]
        return max(self._strength(self._with(r, new)) for r in rest) - before

    def spell_gain(self, card: Card, state: GameState) -> float | None:
        """Strength a spell adds at its best target; None if we cannot tell."""
        text = _text(self.catalog[card.template].text)
        units = self._units(state.board.values())
        before = self._strength(units)
        if found := _GIVE_ALL.search(text):
            bonus, lasts = _bonus(*found.group(1, 2, 3)), found[4]
            options = [[_raise(unit, *bonus) for unit in units]]
        elif found := _GIVE_ONE.search(text):
            tribe = _tribe(found[1])
            bonus, lasts = _bonus(*found.group(2, 3, 4)), found[5]
            options = [
                [*units[:i], _raise(unit, *bonus), *units[i + 1 :]]
                for i, unit in enumerate(units)
                if tribe is None or tribe in unit.tribes
            ]
        else:
            return None
        gain = max(map(self._strength, options), default=before) - before
        return gain if lasts == "permanently" else BRAWL_ONLY * gain

    def long_term(self, card: Card, state: GameState) -> float:
        """How good a buy a character is for later rounds, at its price.

        Only for comparing characters with each other in the same shop. It follows
        what our player bought, which is not proof that those were the best buys.
        """
        params = self.catalog[card.template]
        if params.type != "Character":
            raise ValueError(f"long_term does not cover a {params.type}")
        text = _text(params.text)
        others = [unit.tribes for unit in self._units(state.board.values())]
        value = LEVEL * params.level + COST * card.cost
        value += PAIR * card.makes_pair + TRIPLE * card.makes_triple
        # Good and Evil are on nearly every card, so sharing them says little.
        tribes = self.unit(card).tribes - {"Good", "Evil"}
        value += TRIBE * max((sum(t in o for o in others) for t in tribes), default=0)
        if "Quest:" in text:
            needed = tribes_needed(params.text)
            if not needed or any(needed & tribes for tribes in others):
                value += QUEST * max(0, 1 - state.round / QUEST_ENDS)
        if _GOLD.search(text):
            value += GOLD
        if "can't be put back together" in text:
            value += LOST
        return value

    def _units(self, cards: Iterable[Card]) -> list[Unit]:
        return [self.unit(card) for card in cards if card.template in self.catalog]

    def _strength(self, units: list[Unit]) -> float:
        return sum(
            self.character(unit, units[:i] + units[i + 1 :])
            for i, unit in enumerate(units)
        )

    def _ability(self, unit: Unit, others: Iterable[Unit]) -> float:
        params = unit.params
        text = _text(params.text)
        if _SHOWN.search(text):
            return 0.0
        if summoned := summons(params.text):
            return SUMMON * summoned
        copies = 2 if params.golden else 1
        missing = PAR.get(params.level, 0) * copies - params.attack - params.health
        if not text or missing <= 0 or "Support" in params.keywords:
            return 0.0  # what a support gives already shows in the others' stats
        if _ECONOMY.search(text):
            return ECONOMY * missing
        needed = tribes_needed(params.text)
        if needed and not any(needed & other.tribes for other in others):
            return IDLE * missing
        return ABILITY * missing

    def _with(self, units: list[Unit], new: Unit) -> list[Unit]:
        """The board after adding a character, with the bonuses it gives."""
        units = _apply(units, aura(new.params.text))
        if bonus := support(new.params.text):
            raised = [(i, _apply([unit], bonus)[0]) for i, unit in enumerate(units)]
            raised.sort(key=lambda r: self.character(r[1]) - self.character(units[r[0]]))
            for i, unit in raised[-2:]:
                units = [*units[:i], unit, *units[i + 1 :]]
        return [*units, new]


def _raise(unit: Unit, attack: int, health: int) -> Unit:
    attack, health = unit.attack + attack, unit.health + health
    return replace(unit, attack=max(attack, 0), health=max(health, 0))


def _apply(units: list[Unit], bonus: Aura | None, sign: int = 1) -> list[Unit]:
    if bonus is None:
        return units
    return [
        _raise(unit, sign * bonus.attack, sign * bonus.health)
        if bonus.helps(unit)
        else unit
        for unit in units
    ]


def _without(units: list[Unit], index: int) -> list[Unit]:
    """The board after removing a character, and the bonuses it gave."""
    gone = units[index]
    rest = _apply(units[:index] + units[index + 1 :], aura(gone.params.text), -1)
    helped = SUPPORTED.get(gone.slot, ())
    bonus = support(gone.params.text)
    return [_apply([u], bonus, -1)[0] if u.slot in helped else u for u in rest]
