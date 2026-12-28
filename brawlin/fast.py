"""The compiled engine: the same fights as fight.py, many times faster. The shop is in
fast_shop.py, whole games are in fast_game.py.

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

from .catalog import CARD_TYPES, KEYWORDS, SUBTYPES, CardParams
from .evaluate import Aura, aura, support
from .fight import Fight, Result, Side
from .game import playable
from .shop import Stock
from .shop_cards import casts_again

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

    def sample(self, options: Sequence, count: int) -> list:
        """Some of these, each at most once."""
        options = list(options)
        count = min(count, len(options))
        return [options.pop(self.pick(len(options))) for _ in range(count)]

    def choice(self, options: Sequence):
        return options[self.pick(len(options))]

    def shuffle(self, options: list) -> None:
        options[:] = self.sample(options, len(options))

    def getrandbits(self, bits: int) -> int:
        return self.pick(1 << bits)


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
        self.library = _open(library)
        self.catalog, self.templates = catalog, list(catalog)
        self._numbers = {template: n for n, template in enumerate(self.templates)}
        text = table(catalog.values()).encode()
        self.cards = self.library.cards_new(text, len(text))
        if not self.cards:
            raise ValueError("the engine does not understand this catalog")
        self._room = ROOM
        names = dict.fromkeys(card.name for card in catalog.values())
        self.names = {name: n for n, name in enumerate(names)}

    def __del__(self):
        if getattr(self, "cards", None):
            self.library.cards_free(self.cards)

    def number(self, card: CardParams | None) -> int:
        """What the engine calls a card, or -1 for none."""
        return -1 if card is None else self._numbers[card.uuid]

    def fight(
        self, ours: Side, theirs: Side, seed: int = 0, script: Sequence[int] | None = None
    ) -> End:
        """Before the first blow of a Fight in Python: that one changes the sides.

        A script has the number of the option that chance took, for every choice."""
        boards = _numbers(self.written(ours, theirs))
        chosen = None if script is None else _numbers(script)
        while True:
            out = (ctypes.c_int64 * self._room)()
            size = self.library.fight_run(
                self.cards, boards, len(boards), seed & MASK,
                chosen, len(script or ()), out, self._room,
            )  # fmt: skip
            if size != NO_ROOM:
                break
            self._room *= 2
        if size < 0:
            raise RuntimeError(PROBLEMS[size])
        return self._end(iter(out[:size]))

    def odds(self, ours: Side, theirs: Side, times: int, seed: int = 0) -> Odds:
        boards, out = _numbers(self.written(ours, theirs)), (ctypes.c_int64 * 5)()
        size = self.library.fight_odds(
            self.cards, boards, len(boards), seed & MASK, times, out
        )
        if size < 0:
            raise RuntimeError(PROBLEMS[size])
        return Odds((out[0], out[1]), out[2], (out[3], out[4]))

    def written(self, *sides: Side) -> list[int]:
        """Boards as a row of numbers, for `Reader::side` in lib.rs."""
        number, row = self._numbers, []
        for side in sides:
            row += [side.level, number[side.hero.uuid] if side.hero else -1]
            row += [side.monsters, side.royals]
            for cards in (side.treasures, side.spells):
                row += [len(cards), *(number[card.uuid] for card in cards)]
            row.append(len(side.hand))
            for card in side.hand:
                row += [number[card.params.uuid], card.attack, card.health]
            row.append(len(side.fighters))
            for f in side.fighters:
                row += [number[f.params.uuid], f.attack, f.health, f.slot]
                row += [tribes(f.tribes), f.full, f.quest]
        return row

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
        spoils.lucky, side.fallen, side.summoned, first, tuple(spoils.recruits),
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
    known = Stock({p.uuid: p for p in cards})
    numbers = {p.uuid: n for n, p in enumerate(cards)}
    families = {name: n for n, name in enumerate(dict.fromkeys(map(known.family, cards)))}
    heroes = {p.uuid for p in playable(known)}
    drawn = {p.name for p in cards if p.type == "Character" and p.in_pool}
    lines = []
    for p in cards:
        character = p.type == "Character"
        keywords = sum(1 << n for n, name in enumerate(KEYWORDS) if name in p.keywords)
        golden = known.golden(p)
        fields = [
            p.attack, p.health, p.level, p.cost, CARD_TYPES.index(p.type), p.golden,
            character and p.name in drawn, p.in_pool and not p.golden,
            tribes(set(p.subtypes)), keywords, families[known.family(p)],
            p.id != p.goldens_with, casts_again(p), numbers[golden.uuid] if golden else -1,
            p.uuid in heroes,
            *_bonus(aura(p.text)), *_bonus(support(p.text)),
        ]  # fmt: skip
        name = " ".join(p.name.split())
        lines.append("\t".join([name, *(str(int(field)) for field in fields)]))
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
    shop, count = ctypes.c_void_p, ctypes.c_int64
    library.shop_new.argtypes = ctypes.c_void_p, count, count, seed
    library.shop_load.argtypes = ctypes.c_void_p, numbers, size, seed
    library.shop_new.restype = library.shop_load.restype = shop
    library.shop_free.argtypes, library.shop_free.restype = (shop,), None
    library.shop_next_round.argtypes = library.shop_choices.argtypes = (shop,)
    library.shop_apply.argtypes = shop, size
    library.shop_brawl.argtypes = shop, shop, seed, numbers
    library.shop_speed.argtypes = ctypes.c_void_p, count, seed
    readers = library.shop_state, library.shop_shown, library.shop_moves
    for reader in readers:
        reader.argtypes = shop, numbers, size
    game = ctypes.c_void_p
    library.game_new.argtypes = ctypes.c_void_p, numbers, size, size, seed
    library.game_copy.argtypes, library.game_shop.argtypes = (game, seed), (game, size)
    for maker in (library.game_new, library.game_copy, library.game_shop):
        maker.restype = ctypes.c_void_p
    library.game_free.argtypes, library.game_free.restype = (game,), None
    library.game_apply.argtypes = game, size, size
    library.game_put.argtypes, library.game_put.restype = (game, size, shop), count
    library.game_state.argtypes = library.game_replay.argtypes = game, numbers, size
    for function in (library.game_apply, library.game_state, library.game_replay):
        function.restype = count
    mind, turn, text = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p
    reals = ctypes.POINTER(ctypes.c_float)
    library.mind_new.argtypes = ctypes.c_void_p, text, size, reals, *[size] * 5
    library.turn_new.argtypes = ()
    library.mind_new.restype = library.turn_new.restype = ctypes.c_void_p
    for free in (library.mind_free, library.turn_free):
        free.argtypes, free.restype = (ctypes.c_void_p,), None
    library.mind_choose.argtypes = mind, turn, shop
    library.mind_take.argtypes, library.mind_take.restype = (mind, turn, shop, size), count
    library.turn_is_ending.argtypes = turn, shop
    library.turn_is_ending.restype = count
    library.mind_think.argtypes = mind, turn, shop, reals, size
    library.mind_options.argtypes = mind, turn, shop, numbers, size
    library.mind_options.restype = count
    library.mind_finish.argtypes = mind, game
    library.mind_round.argtypes, library.mind_round.restype = (mind, game, size, seed), count
    for function in (library.mind_choose, library.mind_think, library.mind_finish):
        function.restype = count
    search, exact = ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)
    library.search_new.argtypes = (
        ctypes.c_void_p, reals, size, size, size, numbers, size, exact, size,
    )  # fmt: skip
    library.search_new.restype = search
    library.search_free.argtypes, library.search_free.restype = (search,), None
    library.search_run.argtypes = (
        search, mind, turn, shop, numbers, size, size, ctypes.POINTER(seed), size,
        exact, ctypes.POINTER(shop), size,
    )  # fmt: skip
    library.search_run.restype = count
    line, ends = ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    library.search_start.argtypes = (
        search, mind, turn, shop, numbers, size, ctypes.POINTER(seed), size, ends,
    )  # fmt: skip
    library.line_shop.argtypes, library.line_shop.restype = (line,), shop
    library.turn_place.argtypes = turn, shop, numbers
    library.line_place.argtypes = line, numbers
    library.line_finish.argtypes = search, mind, line, exact, ends
    library.line_free.argtypes, library.line_free.restype = (line,), None
    for function in (
        library.search_start, library.turn_place, library.line_place, library.line_finish,
    ):  # fmt: skip
        function.restype = count
    library.shop_places.argtypes = (
        shop, ctypes.POINTER(shop), size, numbers, size, seed, seed, exact,
    )  # fmt: skip
    library.shop_places.restype = count
    others = library.shop_next_round, library.shop_choices, library.shop_apply
    for function in (*readers, *others, library.shop_brawl, library.shop_speed):
        function.restype = count
    return library
