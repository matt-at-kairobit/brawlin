"""A shop as tokens for a transformer, with nothing left out or summed up.

    seen = tokens(shop.state(), shop.shown(), engine)    # of a FastShop
    row = rebuilt(seen, engine)                          # the state again, exactly

There is a row of numbers for the player and one for every single thing: the hero, each
card on the table, each treasure on offer, and what is remembered for later rounds. The
order of the things means nothing, as each says what it is and where. Cards are given by
their number in the engine, plus 1, and 0 is none. `facts` has what the catalog says
about each card. See docs/value.md.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .catalog import CARD_TYPES, KEYWORDS
from .fast import TRIBES, Engine, table
from .protocol import Zone

PLAYER = (
    "round", "gold", "level", "xp", "health", "income", "bought", "locked", "done",
    "spell used", "one level", "next gold", "next xp", "cheaper", "kills", "consoled",
    "offer attack", "offer health", "monster attack", "puff attack", "puff health",
    "spells cast", "spell discount", "royals upgraded",
    "moves left",
)  # fmt: skip
KINDS = (
    "hero", "board", "hand", "shop", "treasure",
    "cast",  # a spell, this round
    "free spell", "finished quest",
    "gift",  # comes with the next round
    "pick",  # an option of a choice that waits for an answer
)  # fmt: skip
NAMES = (
    "kind", "card",
    "before",  # the card it is again after the next fight
    "slot",  # or its place in a list
    "group",  # which choice a pick is of; for a card, how many others share its slot
)  # fmt: skip
NUMBERS = (
    "attack", "health", "brawl attack", "brawl health", "won attack", "won health",
    "price",  # -1 for the usual one
    "counter", "level", "skip gold",
    "new", "stats known",
    "shown attack", "shown health", "cost", "movable", "pair", "triple",
)  # fmt: skip
TRIBE_BITS = len(TRIBES)
THING = (*NAMES, *NUMBERS, "tribes")  # tribes are bits, or -1 for those of the card
AT = {name: n for n, name in enumerate(THING)}
ZONES = {
    Zone.CHARACTER: "board", Zone.HAND: "hand", Zone.SHOP: "shop",
    Zone.TREASURE: "treasure",
}  # fmt: skip
PICK = 8  # among KINDS in learned.py, which are the kinds of options
ITEM = (
    "slot", "attack", "health", "brawl attack", "brawl health", "won attack",
    "won health", "price", "counter", "tribes", "new",
)  # fmt: skip
SHOWN = "shown attack", "shown health", "cost", "movable", "pair", "triple"


@dataclass(frozen=True)
class Tokens:
    player: np.ndarray  # as PLAYER
    things: np.ndarray  # a row for each, as THING


class _Row:
    def __init__(self, numbers: Sequence[int]):
        self.numbers, self.at = numbers, 0

    def take(self, count: int) -> Sequence[int]:
        self.at += count
        return self.numbers[self.at - count : self.at]

    def one(self) -> int:
        return self.take(1)[0]

    def listed(self) -> Sequence[int]:
        return self.take(self.one())


def tokens(
    state: Sequence[int], shown: Sequence[Sequence[int]], engine: Engine
) -> Tokens:
    """From what `state` and `shown` of a FastShop tell, or those of fast_shop.py."""
    row, things = _Row(state), []
    named = _named(engine)

    def add(kind: str, card: int = -1, **known: int) -> None:
        thing = [0] * len(THING)
        thing[0], thing[1], thing[-1] = KINDS.index(kind), card + 1, -1
        for name, value in known.items():
            thing[AT[name.replace("_", " ")]] = value
        things.append(thing)

    hero, player = row.one(), row.take(len(PLAYER))
    if hero >= 0:
        add("hero", hero)
    for n, card in enumerate(row.listed()):
        add("cast", card, slot=n)
    for kind in ("free spell", "finished quest"):
        for name in row.listed():
            add(kind, named[name])
    for n in range(row.one()):
        card, level, known, attack, health = row.take(5)
        add(
            "gift", card, slot=n, level=level, stats_known=known,
            attack=attack, health=health,
        )  # fmt: skip
    taken: dict[tuple[int, int], int] = {}
    if row.one() != len(shown):
        raise ValueError("these are the cards of another state")
    for marks in shown:
        card, zone, *rest, before = row.take(3 + len(ITEM))
        thing = [0] * len(THING)
        spot = zone, rest[0]
        thing[:5] = KINDS.index(ZONES[zone]), card + 1, before + 1, 0, taken.get(spot, 0)
        taken[spot] = taken.get(spot, 0) + 1
        for names, values in ((ITEM, rest), (SHOWN, marks)):
            for name, value in zip(names, values, strict=True):
                thing[AT[name]] = value
        things.append(thing)
    for group in range(row.one()):
        skip_gold = row.one()
        for n, card in enumerate(row.listed()):
            add("pick", card, slot=n, group=group, skip_gold=skip_gold)
    return Tokens(
        np.array(player, np.int32),
        np.array(things, np.int32).reshape(-1, len(THING)),
    )


def about(options: Sequence[Sequence[int]], seen: Tokens) -> np.ndarray:
    """What Turn.options tells, with the cards as rows of `seen.things`, from 1, and 0 for
    none. So an option is about one card, also if there are equal ones."""
    kinds = seen.things[:, 0]
    on_table = np.isin(kinds, [KINDS.index(kind) for kind in ZONES.values()])
    table, picks = (
        int(found.argmax()) + 1 if found.any() else 0
        for found in (on_table, kinds == KINDS.index("pick"))
    )
    rows = np.array(options, np.int32).reshape(-1, 3)
    kind, card, target = rows.T
    first = np.where(kind == PICK, picks, table)
    return np.stack(
        [kind, np.where(card < 0, 0, first + card), np.where(target < 0, 0, table + target)],
        axis=1,
    ).astype(np.int32)


def rebuilt(seen: Tokens, engine: Engine) -> list[int]:
    """The state that these tokens are of, with its cards in the order of `tidy`."""
    names = list(engine.names)
    cards = list(engine.catalog.values())
    found: dict[str, list[dict[str, int]]] = {kind: [] for kind in KINDS}
    for thing in seen.things.tolist():
        found[KINDS[thing[0]]].append(dict(zip(THING, thing, strict=True)))
    for kind in KINDS:
        found[kind].sort(key=lambda t: (t["group"], t["slot"]))
    row = [found["hero"][0]["card"] - 1 if found["hero"] else -1, *seen.player.tolist()]
    row += [len(found["cast"]), *(t["card"] - 1 for t in found["cast"])]
    for kind in ("free spell", "finished quest"):
        numbers = [names.index(cards[t["card"] - 1].name) for t in found[kind]]
        row += [len(numbers), *sorted(numbers)]
    row.append(len(found["gift"]))
    for t in found["gift"]:
        row += [t["card"] - 1, t["level"], t["stats known"], t["attack"], t["health"]]
    items = [(zone, t) for zone, kind in ZONES.items() for t in found[kind]]
    items.sort(key=lambda item: (item[0], item[1]["slot"], item[1]["group"]))
    row.append(len(items))
    for zone, t in items:
        row += [t["card"] - 1, int(zone), *(t[name] for name in ITEM), t["before"] - 1]
    choices: dict[int, list[dict[str, int]]] = {}
    for t in found["pick"]:
        choices.setdefault(t["group"], []).append(t)
    row.append(len(choices))
    for options in choices.values():
        row += [options[0]["skip gold"], len(options), *(t["card"] - 1 for t in options)]
    return row


def tidy(state: Sequence[int]) -> list[int]:
    """The same state with its cards ordered by zone and slot. The engine keeps them in
    the order they came, which is the one thing that tokens do not tell."""
    row = _Row(state)
    row.take(1 + len(PLAYER))
    for _ in range(3):
        row.listed()
    row.take(5 * row.one())
    count, start, wide = row.one(), row.at, 3 + len(ITEM)
    items = [row.take(wide) for _ in range(count)]
    items.sort(key=lambda item: (item[1], item[2]))
    between = [number for item in items for number in item]
    return [*state[:start], *between, *state[row.at :]]


def cards_at(state: Sequence[int]) -> tuple[int, int]:
    """Where the cards of a state start, right after their number, and how many numbers
    each has: which card, its zone, those of ITEM, and what it was before."""
    row = _Row(state)
    row.take(1 + len(PLAYER))
    for _ in range(3):
        row.listed()
    row.take(5 * row.one())
    row.one()
    return row.at, 3 + len(ITEM)


def _named(engine: Engine) -> dict[int, int]:
    """The first card with each name, by the numbers of the engine."""
    if not hasattr(engine, "_first_named"):
        first: dict[int, int] = {}
        for n, card in enumerate(engine.catalog.values()):
            first.setdefault(engine.names[card.name], n)
        engine._first_named = first
    return engine._first_named


# What the catalog says


@dataclass(frozen=True)
class Facts:
    """About every card, with a row of zeros first for none."""

    numbers: np.ndarray
    names: np.ndarray  # plain and upgraded cards share theirs, from 1


def facts(engine: Engine) -> Facts:
    """Cost, stats, type, tribes, keywords and what the text means, as far as the
    evaluator can read it. All between -1 and 1."""
    from .fast_player import meanings

    cards = list(engine.catalog.values())
    rows = []
    for card, line, text in zip(
        cards, table(cards).split("\n"), meanings(engine, ()).split("\n"), strict=True
    ):
        kind = [card.type == known for known in CARD_TYPES]
        words = [word in card.keywords for word in KEYWORDS]
        row = [card.golden, card.in_pool, card.level, card.cost, card.attack, card.health]
        row += [*kind, *words, *_bits(sum(TRIBES[t] for t in set(card.subtypes)))]
        # For "Your Dwarves have +1/+1" and "Support: ...": who, attack, health.
        for whom, attack, health in np.array(line.split("\t")[-6:], int).reshape(2, 3):
            row += [whom != -2, attack, health, *_bits(0 if whom == -2 else int(whom))]
        meant = [float(field) for field in text.split("\t")[:-1]]
        for n, value in enumerate(meant):
            row += _bits(int(value)) if n in MASKS else [value]
        rows.append(row)
    numbers = np.array([[0] * len(rows[0]), *rows], np.float32)
    most = np.abs(numbers).max(axis=0)
    numbers = numbers[:, most > 0] / most[most > 0]
    return Facts(numbers, np.array([0, *(1 + engine.names[card.name] for card in cards)]))


MASKS = (2, 4, 11, 17)  # the fields of `meanings` that name tribes


def _bits(tribes: int) -> list[int]:
    """-1 is everyone."""
    return [tribes >> n & 1 for n in range(TRIBE_BITS)]
