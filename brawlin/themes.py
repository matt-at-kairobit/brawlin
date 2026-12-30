"""Boards with a plan, to start from in the middle of a game.

    gifts = plan(seed, seats)                    # who gets what, and when
    numbers = themed(shop.state(), engine, gifts.gifts[seat].name, rng)

Some cards are worth little until there are several that go together: with two Dwarves a
board is no better than before, with six and Lordy it wins. A player that never had them
judges them by their attack and health, and a search that is judged by that player learns
to leave them alone. So in some games to learn from, a player is given a part of such a
board, or all of it, and then plays on.

What is given is about as much as what it replaces: upgraded for upgraded, nothing above the
player's level, and with what the one before had gained, up to 1 for each round. A card that
the theme is about may be in the shop instead, so that there is something to find.

Someone else gets a whole board, with everything that the theme is about, as soon as the level
allows all of it. And a third one goes for a build by itself (builds.py), and plays on
freely once it is there. See docs/player.md.
"""

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache

from .catalog import CardParams
from .fast import Engine
from .moves import BOARD_SLOTS
from .protocol import Zone
from .tokens import ITEM, cards_at

ROUNDS = range(5, 13)  # when it may happen
TOP = 6  # the level that a whole board waits for
EARLY = range(4, 7)  # when who lives on spells gets them: later there is no time to grow
STAY_SMALL = ("Peter Pants",)  # heroes that never level
IN_SHOP = 0.4  # how often a card that the theme is about is on offer, not on the board
TREASURES = 3  # that one can have
COPIES = 2  # of a character that is not upgraded: with three they would be one


@dataclass(frozen=True)
class Theme:
    about: tuple[str, ...]  # the cards that make it work
    tribe: str = ""  # with everyone of it
    others: tuple[str, ...] = ()  # and these
    weight: int = 1
    least: int = 2  # characters that are given
    most: int = 7
    treasures: tuple[str, ...] = ()  # it is about these too
    early: bool = False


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
    # Spells for next to nothing, and who grows with each of them.
    "spells": Theme(
        ("Spell Weaver", "Wizard's Familiar"),
        others=("Cinder-Ella", "Sleeping Princess", "Aon", "Scion of the Storm"),
        weight=2, most=4, treasures=("Merlin's Hat", "Crystal Ball"), early=True,
    ),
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
# What a player can go for without losing much, once a card that it is about turns up:
# measured, see docs/player.md. Royals, Mages and Animals cost more.
WITHIN_REACH = "dwarves", "treants", "echowood", "scam", "faeries", "monsters"


@dataclass(frozen=True)
class Gift:
    """A board, or a part of one, at the start of the first round when it is time."""

    name: str
    round: int = 1
    level: int = 1
    whole: bool = False


@dataclass(frozen=True)
class Gifts:
    gifts: dict[int, Gift] = field(default_factory=dict)  # by seat
    builds: dict[int, str] = field(default_factory=dict)  # who goes for one, by seat
    seats: tuple[int, ...] = ()  # all who could have got something


def plan(seed: int, seats: Sequence[int], only: str = "") -> Gifts:
    """Of these seats, one gets a part of a board, one a whole one, and one goes for a
    build. The same seed gives the same. With `only`, it is always about this theme."""
    rng = random.Random(f"{seed} themes")
    chosen = rng.sample(list(seats), min(3, len(seats)))
    wholes = {name: theme for name, theme in THEMES.items() if theme.most > 1}
    within, all_of = {name: THEMES[name] for name in WITHIN_REACH}, THEMES
    if only:
        within = wholes = all_of = {only: THEMES[only]}
    gifts, builds = {}, {}
    for seat, kind in zip(chosen, rng.sample(range(3), 3), strict=False):
        if kind == 0:
            builds[seat] = _drawn(rng, within)
        elif kind == 1:
            gifts[seat] = Gift(_drawn(rng, wholes), level=TOP, whole=True)
        else:
            name = _drawn(rng, all_of)
            if THEMES[name].early:
                gifts[seat] = spells(rng)
            else:
                gifts[seat] = Gift(name, rng.choice(ROUNDS))
    return Gifts(gifts, builds, tuple(seats))


def spells(rng: random.Random) -> Gift:
    """What there is for those who live on spells, and for those who never grow up: a
    hero that stays at level 3 has little else."""
    return Gift("spells", rng.choice(EARLY), 3)


def _drawn(rng: random.Random, themes: dict[str, Theme]) -> str:
    return rng.choices(list(themes), [theme.weight for theme in themes.values()])[0]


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


@lru_cache(maxsize=32)
def treasures(engine: Engine, name: str) -> tuple[int, ...]:
    """The treasures that a theme is about."""
    known = {
        card.name: number for number, card in enumerate(engine.catalog.values())
        if card.type == "Treasure" and card.in_pool and card.in_build
    }  # fmt: skip
    return tuple(known[one] for one in THEMES[name].treasures if one in known)


def versions(engine: Engine, number: int) -> list[int]:
    """This character, and the upgraded one if there is one."""
    golden = _known(engine)[2]
    return [number, golden[number]] if number in golden else [number]


def themed(
    state: Sequence[int], engine: Engine, name: str, rng: random.Random,
    whole: bool = False,
) -> list[int] | None:
    """The state of a shop with some characters of the board replaced, or None if there
    is nothing to give yet. If it is to be `whole`, everyone who does not fit goes, empty
    places are filled, and all that the theme is about is there."""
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
        shop = not whole and offers and rng.random() < IN_SHOP
        (later if shop else wanted).append(number)
    rng.shuffle(wanted)
    if whole:  # one more of them now and then, but first those that are missing
        here = {plain_of.get(state[row], state[row]) for row in board}
        wanted = [number for number in wanted if number not in here]
        others = [*others, *about]

    # Who fits already stays. Of the others, half of the time the weakest go first.
    fitting = {*about, *others}
    going = [row for row in board if plain_of.get(state[row], state[row]) not in fitting]
    rng.shuffle(going)
    if rng.random() < 0.5:
        going.sort(key=lambda row: state[row + 2 + ATTACK] + state[row + 2 + HEALTH])
    if not whole:
        going = going[: rng.randint(theme.least, theme.most)]
    free = sorted(set(BOARD_SLOTS) - {state[row + 2] for row in board}) if whole else []
    if (short := len(wanted) - len(going) - len(free)) > 0:
        fits = [row for row in board if row not in going]
        fits = [row for row in fits if plain_of.get(state[row], state[row]) not in about]
        fits.sort(key=lambda row: state[row + 2 + ATTACK] + state[row + 2 + HEALTH])
        going += fits[:short]

    copies = Counter(
        state[row] for row in rows if state[row + 1] in (Zone.CHARACTER, Zone.HAND)
    )
    given = 0

    def one_of_them(upgrade: bool) -> int | None:
        nonlocal wanted
        options = [
            number for number in wanted[:1] or others
            if (upgrade and number in golden) or copies[number] < COPIES
        ]  # fmt: skip
        wanted = wanted[1:]
        if not options:
            return None
        # Better ones more often, as someone who plays this would have by now.
        (number,) = rng.choices(options, [cards[one].level ** 2 for one in options])
        if upgrade and number in golden:
            number = golden[number]
        copies[number] += 1
        return number

    for row in going:
        if (number := one_of_them(cards[state[row]].golden)) is not None:
            copies[state[row]] -= 1
            _put(state, row, wide, number, cards, state[1])
            given += 1
    for slot in free:
        if (number := one_of_them(False)) is not None:
            card = cards[number]
            _add(state, number, Zone.CHARACTER, slot, card.attack, card.health)
            given += 1
    found = [n for n in treasures(engine, name) if cards[n].level <= level]
    if found and not whole:  # mostly all, but one alone has its use too
        found = rng.sample(found, rng.choice((1, *[len(found)] * 2)))
    given += _treasured(state, found, cards)
    rng.shuffle(offers)
    for row, number in zip(offers, later, strict=False):
        _put(state, row, wide, number, cards)
        given += 1
    return state if given else None


ATTACK, HEALTH = ITEM.index("attack"), ITEM.index("health")


def _add(state, number: int, zone: Zone, slot: int, attack=0, health=0) -> None:
    """One more thing on the table, behind the others."""
    start, wide = cards_at(state)
    known = dict.fromkeys(ITEM, 0) | {
        "slot": slot, "attack": attack, "health": health, "price": -1, "tribes": -1,
    }  # fmt: skip
    end = start + state[start - 1] * wide
    state[end:end] = [number, int(zone), *(known[name] for name in ITEM), -1]
    state[start - 1] += 1


def _treasured(state, wanted: Sequence[int], cards) -> int:
    """With these treasures, instead of the lowest ones if there is no room."""
    start, wide = cards_at(state)
    given = 0
    for number in wanted:
        rows = [start + n * wide for n in range(state[start - 1])]
        held = [row for row in rows if state[row + 1] == Zone.TREASURE]
        if any(state[row] == number for row in held):
            continue
        free = set(range(TREASURES)) - {state[row + 2] for row in held}
        if free:
            _add(state, number, Zone.TREASURE, min(free))
        else:
            others = [row for row in held if state[row] not in wanted]
            row = min(others, key=lambda row: cards[state[row]].level)
            state[row] = number
            for name in ("counter", "new"):
                state[row + 2 + ITEM.index(name)] = 0
        given += 1
    return given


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
