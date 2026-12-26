"""The compiled engine: the same fights as fight.py, many times faster.

    engine = Engine(catalog)              # once
    end = engine.fight(ours, theirs, 1)   # an End, for this seed
    odds = engine.odds(ours, theirs, 500, 1)

It has to be built first, which needs Rust: `cargo build --release` in engine/. The
sides are those of fight.py, and stay as they are. See docs/fast-engine.md.
"""

import ctypes
import os
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from .catalog import KEYWORDS, SUBTYPES, CardParams
from .evaluate import Aura, aura, support
from .fight import Fight, Result, Side

FOLDER = Path(__file__).parents[1] / "engine" / "target" / "release"
FILE = {"win32": "brawlin_engine.dll", "darwin": "libbrawlin_engine.dylib"}
LIBRARY = Path(
    os.environ.get("BRAWLIN_ENGINE")
    or FOLDER / FILE.get(sys.platform, "libbrawlin_engine.so")
)
TRIBES = {name: 1 << n for n, name in enumerate(SUBTYPES.values())}
ROOM = 1024  # numbers that a fight can leave behind; more are asked for if needed
NO_ROOM = -2
PROBLEMS = {-1: "the engine failed", -3: "the script does not fit this fight"}
MASK = (1 << 64) - 1


class NotBuilt(RuntimeError):
    """There is no compiled engine on this computer."""


@dataclass(frozen=True)
class Left:
    """One of those who started the fight, at its end."""

    attack: int
    health: int
    full: int
    quest: int
    became: int | None  # these are template ids
    reborn: bool
    broken: bool
    dead: bool
    gained: tuple[int, int]
    bonus: tuple[int, int]


@dataclass(frozen=True)
class Standing:
    """Someone on the board at the end."""

    slot: int
    template: int
    attack: int
    health: int
    full: int
    tribes: int
    bonus: tuple[int, int]


@dataclass(frozen=True)
class SideEnd:
    gold: int
    offers: int
    monsters: int
    puffs: int
    discount: int
    lucky: int
    fallen: int
    summoned: int
    first_dead: int | None  # which of the fighters, or -1 for one that was summoned
    recruits: tuple[bool, ...]
    fighters: tuple[Left, ...]
    board: tuple[Standing, ...]


@dataclass(frozen=True)
class End:
    result: Result
    choices: int  # that chance made
    sides: tuple[SideEnd, SideEnd]


@dataclass(frozen=True)
class Odds:
    wins: tuple[int, int]
    draws: int
    damage: tuple[int, int]  # that each side took in all these fights


class Luck:
    """The engine's own generator (SplitMix64), for fights in Python with its luck."""

    def __init__(self, seed: int):
        self.state, self.count = seed & MASK, 0

    def pick(self, options: int) -> int:
        self.count += 1
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return ((z ^ (z >> 31)) * options) >> 64


class SameLuck(Fight):
    """The Python engine with the luck of the compiled one."""

    def __init__(self, cards, ours: Side, theirs: Side, seed: int):
        super().__init__(cards, ours, theirs)
        self.luck = Luck(seed)

    def pick(self, why, source, options):
        return options[self.luck.pick(len(options))]


class Engine:
    def __init__(self, catalog: dict[int, CardParams], library: str | Path = LIBRARY):
        if not Path(library).exists():
            raise NotBuilt(f"no engine at {library}: run cargo build --release in engine/")
        self._library = _open(library)
        self.templates = list(catalog)
        self._numbers = {template: n for n, template in enumerate(self.templates)}
        text = table(catalog.values()).encode()
        self._cards = self._library.cards_new(text, len(text))
        if not self._cards:
            raise ValueError("the engine does not understand this catalog")
        self._room = ROOM

    def __del__(self):
        if getattr(self, "_cards", None):
            self._library.cards_free(self._cards)

    def fight(
        self, ours: Side, theirs: Side, seed: int = 0, script: Sequence[int] | None = None
    ) -> End:
        """Before the first blow of a Fight in Python: that one changes the sides.

        A script has the number of the option that chance took, for every choice."""
        boards = self._written(ours, theirs)
        chosen = None if script is None else _numbers(script)
        while True:
            out = (ctypes.c_int64 * self._room)()
            size = self._library.fight_run(
                self._cards, boards, len(boards), seed & MASK,
                chosen, len(script or ()), out, self._room,
            )  # fmt: skip
            if size != NO_ROOM:
                break
            self._room *= 2
        if size < 0:
            raise RuntimeError(PROBLEMS[size])
        return self._end(iter(out[:size]))

    def odds(self, ours: Side, theirs: Side, times: int, seed: int = 0) -> Odds:
        boards, out = self._written(ours, theirs), (ctypes.c_int64 * 5)()
        size = self._library.fight_odds(
            self._cards, boards, len(boards), seed & MASK, times, out
        )
        if size < 0:
            raise RuntimeError(PROBLEMS[size])
        return Odds((out[0], out[1]), out[2], (out[3], out[4]))

    def _written(self, *sides: Side) -> ctypes.Array:
        """Both boards as a row of numbers, for `Boards::read` in lib.rs."""
        number, row = self._numbers, []
        for side in sides:
            row += [side.level, number[side.hero.uuid] if side.hero else -1]
            for cards in (side.treasures, side.spells):
                row += [len(cards), *(number[card.uuid] for card in cards)]
            row.append(len(side.hand))
            for card in side.hand:
                row += [number[card.params.uuid], card.attack, card.health]
            row.append(len(side.fighters))
            for f in side.fighters:
                row += [number[f.params.uuid], f.attack, f.health, f.slot]
                row += [tribes(f.tribes), f.full, f.quest]
        return _numbers(row)

    def _end(self, row: Iterator[int]) -> End:
        winner, damage, attacks, choices = _take(row, 4)
        result = Result(None if winner < 0 else winner, damage, attacks)
        return End(result, choices, (self._side(row), self._side(row)))

    def _side(self, row: Iterator[int]) -> SideEnd:
        counts, first = _take(row, 8), next(row)
        recruits = tuple(map(bool, _take(row, next(row))))
        fighters = []
        for _ in range(next(row)):
            attack, health, full, quest, became, *flags = _take(row, 8)
            became = None if became < 0 else self.templates[became]
            gained, bonus = _take(row, 2), _take(row, 2)
            flags = map(bool, flags)
            left = Left(attack, health, full, quest, became, *flags, gained, bonus)
            fighters.append(left)
        board = []
        for _ in range(next(row)):
            slot, card, *stats = _take(row, 6)
            board.append(Standing(slot, self.templates[card], *stats, _take(row, 2)))
        first = {-1: None, -2: -1}.get(first, first)
        return SideEnd(*counts, first, recruits, tuple(fighters), tuple(board))


def ended(fight: Fight, result: Result, choices: int) -> End:
    """What a fight in Python left behind, to compare."""
    return End(result, choices, tuple(map(_side_end, fight.sides)))


def _side_end(side: Side) -> SideEnd:
    spoils, first = side.spoils, side.spoils.first_dead
    if first is not None:
        first = side.fighters.index(first) if first in side.fighters else -1
    return SideEnd(
        spoils.gold, spoils.offers, spoils.monsters, spoils.puffs, spoils.discount,
        spoils.lucky, len(side.dead), side.summoned, first, tuple(spoils.recruits),
        tuple(
            Left(
                f.attack, f.health, f.full, f.quest, f.became and f.became.uuid,
                f.reborn, f.broken, f.dead, f.gained, f.bonus,
            )
            for f in side.fighters
        ),
        tuple(
            Standing(
                f.slot, f.params.uuid, f.attack, f.health, f.full, tribes(f.tribes),
                f.bonus,
            )
            for f in side.alive()
        ),
    )  # fmt: skip


def tribes(names) -> int:
    return sum(TRIBES[name] for name in names)


def table(cards) -> str:
    """The catalog for `Cards::parse` in cards.rs: a line for every card."""
    cards = list(cards)
    drawn = {p.name for p in cards if p.type == "Character" and p.in_pool}
    lines = []
    for p in cards:
        character = p.type == "Character"
        keywords = sum(1 << n for n, name in enumerate(KEYWORDS) if name in p.keywords)
        numbers = [
            p.attack, p.health, p.level, p.cost, character, p.golden,
            character and p.name in drawn, tribes(set(p.subtypes)), keywords,
            *_bonus(aura(p.text)), *_bonus(support(p.text)),
        ]  # fmt: skip
        name = " ".join(p.name.split())
        lines.append("\t".join([name, *(str(int(number)) for number in numbers)]))
    return "\n".join(lines)


def _bonus(found: Aura | None) -> tuple[int, int, int]:
    if found is None:
        return -2, 0, 0
    helped = -1 if found.tribe is None else TRIBES.get(found.tribe, 0)
    return helped, found.attack, found.health


def _numbers(row: Sequence[int]) -> ctypes.Array:
    return (ctypes.c_int64 * len(row))(*row)


def _take(row: Iterator[int], count: int) -> tuple[int, ...]:
    return tuple(next(row) for _ in range(count))


def _open(path: str | Path) -> ctypes.CDLL:
    library = ctypes.CDLL(str(path))
    numbers, size, seed = ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, ctypes.c_uint64
    library.cards_new.argtypes = ctypes.c_char_p, size
    library.cards_new.restype = ctypes.c_void_p
    library.cards_free.argtypes = (ctypes.c_void_p,)
    library.cards_free.restype = None
    library.fight_run.argtypes = (
        ctypes.c_void_p, numbers, size, seed, numbers, size, numbers, size,
    )  # fmt: skip
    library.fight_run.restype = ctypes.c_int64
    library.fight_odds.argtypes = ctypes.c_void_p, numbers, size, seed, seed, numbers
    library.fight_odds.restype = ctypes.c_int64
    return library
