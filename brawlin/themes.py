"""Boards with a plan, to start from in the middle of a game.

    gifts = plan(seed, seats)                    # who gets which theme, and when
    numbers = themed(shop.state(), engine, gifts.themes[seat], rng)

Some cards are worth little until there are several that go together: with two Dwarves a
board is no better than before, with six and Lordy it wins. A player that never had them
judges them by their attack and health, and a search that is judged by that player learns
to leave them alone. So in some games to learn from, a player is given a part of such a
board, or all of it, and then plays on.

What is given is about as much as what it replaces: upgraded for upgraded, nothing above the
player's level, and with what the one before had gained, up to 1 for each round. A card that the theme is about may be in the shop instead, so that there is
something to find. See docs/player.md.
"""

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache

from .catalog import CardParams
from .fast import Engine
from .protocol import Zone
from .tokens import ITEM, cards_at

ROUNDS = range(5, 13)  # when it may happen
SEATS = 2  # that get something, in a game
IN_SHOP = 0.4  # how often a card that the theme is about is on offer, not on the board
COPIES = 2  # of a character that is not upgraded: with three they would be one


@dataclass(frozen=True)
class Theme:
    about: tuple[str, ...]  # the cards that make it work
    tribe: str = ""  # with everyone of it
    others: tuple[str, ...] = ()  # and these
    weight: int = 1
    least: int = 2  # characters that are given
    most: int = 7


# The single cards are those that our player misjudged most, upgraded, in fights.
THEMES = {
    "dwarves": Theme(("Lordy",), "Dwarf", weight=3),
    "echowood": Theme(
        ("Echowood", "Good Boy"),
        others=("Friendly Spirit", "Robin Wood", "Ashwood Elm", "Burn Beard"),
        weight=2,
    ),
    "treants": Theme(("Ashwood Elm", "Burn Beard"), "Treant"),
    "faeries": Theme(
        ("Shoulder Faeries",),
        others=(
            "Good Boy", "Friendly Spirit", "Robin Wood", "The Green Knight", "Hercules",
            "Bearstine", "Baby Bear", "Oni Tyrant", "The Great Pumpkin", "Doombreath",
            "Three Big Pigs", "Southern Siren", "Burn Beard",
        ),
    ),  # fmt: skip
    # What gets around attack and health, and makes more of that when it dies.
    "scam": Theme(
        ("The Great Pumpkin",),
        others=("Medusa", "Cupid", "Rotten Appletree", "Doombreath"),
        weight=2,
    ),
    "royals": Theme(("King Arthur", "Hercules"), "Royal"),
    "mages": Theme(("Scion of the Storm", "Aon"), "Mage"),
    "monsters": Theme(("Oni Tyrant", "The Great Pumpkin"), "Monster"),
    "animals": Theme(("Good Boy", "Bearstine"), "Animal"),
    "single": Theme(
        (
            "Echowood", "Shoulder Faeries", "Burn Beard", "Rotten Appletree", "Doombreath",
            "Copycat", "Medusa", "Soltak Ancient", "Cupid", "Lordy",
        ),
        weight=2, least=1, most=1,
    ),
}  # fmt: skip


@dataclass(frozen=True)
class Gifts:
    round: int  # at the start of which
    themes: dict[int, str] = field(default_factory=dict)  # by seat


def plan(seed: int, seats: Sequence[int]) -> Gifts:
    """For some of these seats. The same seed gives the same."""
    rng = random.Random(f"{seed} themes")
    chosen = rng.sample(list(seats), min(SEATS, len(seats)))
    weights = [theme.weight for theme in THEMES.values()]
    return Gifts(
        rng.choice(ROUNDS),
        {seat: rng.choices(list(THEMES), weights)[0] for seat in sorted(chosen)},
    )


@lru_cache(maxsize=4)
def _known(engine: Engine) -> tuple[list[CardParams], dict[str, int], dict[int, int]]:
    """All cards, the characters on offer by name, and the upgraded one of each."""
    cards = list(engine.catalog.values())
    ids = {card.id: number for number, card in enumerate(cards) if card.in_build}
    plain, golden = {}, {}
    for number, card in enumerate(cards):
        if card.type != "Character" or card.golden or not card.in_pool or not card.in_build:
            continue
        plain.setdefault(card.name, number)
        upgraded = ids.get(card.other_version)
        if upgraded is not None and cards[upgraded].golden:
            golden[number] = upgraded
    return cards, plain, golden


def members(engine: Engine, name: str) -> tuple[list[int], list[int]]:
    """The cards that a theme is about, and the others that go with them."""
    cards, plain, _ = _known(engine)
    theme = THEMES[name]
    about = [plain[one] for one in theme.about if one in plain]
    others = [plain[one] for one in theme.others if one in plain]
    others += [n for n in plain.values() if theme.tribe in cards[n].subtypes]
    return about, sorted(set(others) - set(about))


def themed(
    state: Sequence[int], engine: Engine, name: str, rng: random.Random
) -> list[int] | None:
    """The state of a shop with some characters of the board replaced, or None if there
    is nothing to give yet."""
    cards, _, golden = _known(engine)
    theme, state = THEMES[name], list(state)
    plain_of = {upgraded: number for number, upgraded in golden.items()}
    start, wide = cards_at(state)
    rows = [start + n * wide for n in range(state[start - 1])]
    board = [row for row in rows if state[row + 1] == Zone.CHARACTER]
    offers = [
        row for row in rows
        if state[row + 1] == Zone.SHOP and cards[state[row]].type == "Character"
    ]  # fmt: skip
    level = state[3]
    about, others = (
        [n for n in part if cards[n].level <= level] for part in members(engine, name)
    )
    if theme.most == 1:
        about = rng.sample(about, min(1, len(about)))
    wanted, later = [], []
    for number in about:
        (later if offers and rng.random() < IN_SHOP else wanted).append(number)
    rng.shuffle(wanted)

    # Who fits already stays. Of the others, half of the time the weakest go first.
    fitting = {*about, *others}
    going = [row for row in board if plain_of.get(state[row], state[row]) not in fitting]
    rng.shuffle(going)
    if rng.random() < 0.5:
        going.sort(key=lambda row: state[row + 2 + ATTACK] + state[row + 2 + HEALTH])
    going = going[: rng.randint(theme.least, theme.most)]

    copies = Counter(
        state[row] for row in rows if state[row + 1] in (Zone.CHARACTER, Zone.HAND)
    )
    given = 0
    for row in going:
        upgrade = cards[state[row]].golden
        options = [
            number for number in wanted[:1] or others
            if (upgrade and number in golden) or copies[number] < COPIES
        ]  # fmt: skip
        wanted = wanted[1:]
        if not options:
            continue
        # Better ones more often, as someone who plays this would have by now.
        (number,) = rng.choices(options, [cards[one].level ** 2 for one in options])
        if upgrade and number in golden:
            number = golden[number]
        copies[number] += 1
        copies[state[row]] -= 1
        _put(state, row, wide, number, cards, state[1])
        given += 1
    rng.shuffle(offers)
    for row, number in zip(offers, later, strict=False):
        _put(state, row, wide, number, cards)
        given += 1
    return state if given else None


ATTACK, HEALTH = ITEM.index("attack"), ITEM.index("health")


def _put(state, row: int, wide: int, number: int, cards, most: int | None = None) -> None:
    """Another card in the same place, with what the one before had gained."""
    old, new = cards[state[row]], cards[number]
    gains = (
        max(0, state[row + 2 + ATTACK] - (old.attack or 0)),
        max(0, state[row + 2 + HEALTH] - (old.health or 0)),
    )
    if most is not None:
        gains = tuple(min(gain, most) for gain in gains)
    slot = state[row + 2 + ITEM.index("slot")]
    fresh = dict.fromkeys(ITEM, 0) | {
        "slot": slot, "attack": new.attack + gains[0], "health": new.health + gains[1],
        "price": -1, "tribes": -1,
    }  # fmt: skip
    state[row] = number
    state[row + 2 : row + wide] = [*(fresh[name] for name in ITEM), -1]
