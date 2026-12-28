"""The shop of the compiled engine: the same as shop.py, many times faster.

    shop = FastShop(engine, hero, seed=1)     # with an Engine of fast.py
    shop.next_round()
    while not shop.done:
        shop.apply(random.randrange(len(shop.moves())))
    result = shop.brawl(other)

Moves are given by their number in the list, which has the order of legal_moves. The
rest is there to compare the two engines: `SameLuckShop` is the shop in Python with the
luck of the compiled one, and `state`, `shown` and `moves` tell the same of it as the
methods of FastShop do. See docs/fast-engine.md.
"""

import ctypes

from .catalog import CardParams
from .fast import MASK, NO_ROOM, PROBLEMS, Engine, Luck, tribes
from .fight import Result
from .moves import Move, legal_moves
from .protocol import Zone
from .shop import (
    HERO_CHOICES,
    MAX_LEVEL,
    START_HEALTH,
    TOP_LEVEL_WEIGHT,
    TREASURE_CHOICES,
    Shop,
)
from .shop_cards import fits

ACTS = (
    "end turn", "lock", "roll", "cast", "buy", "sell", "play", "reposition", "pick",
    "skip",
)  # fmt: skip
WEIGHT = 10  # of a character, in the engine's whole numbers
ROOM = 4096


class FastShop:
    def __init__(
        self,
        engine: Engine,
        hero: CardParams | None = None,
        seed: int = 0,
        health: int = START_HEALTH,
        numbers: list[int] | None = None,
    ):
        """With `numbers`, it goes on from a state instead."""
        self.engine, self._library = engine, engine.library
        if numbers is None:
            self.pointer = self._library.shop_new(
                engine.cards, engine.number(hero), health, seed & MASK
            )
        else:
            row = (ctypes.c_int64 * len(numbers))(*numbers)
            self.pointer = self._library.shop_load(
                engine.cards, row, len(row), seed & MASK
            )
        if not self.pointer:
            raise RuntimeError(PROBLEMS[-1])

    @classmethod
    def of(cls, engine: Engine, game, seat: int) -> "FastShop":
        """That of a player in a FastGame, only to look at."""
        pointer = engine.library.game_shop(game.pointer, seat)
        if not pointer:
            raise IndexError("no such player")
        return cls.borrowed(engine, game, pointer)

    @classmethod
    def borrowed(cls, engine: Engine, owner, pointer: int) -> "FastShop":
        """One that belongs to a game or a line of a search, which stays as long."""
        shop = cls.__new__(cls)
        shop.engine, shop._library, shop._game = engine, engine.library, owner
        shop.pointer = pointer
        return shop

    @classmethod
    def at(cls, engine: Engine, pointer: int) -> "FastShop":
        """One that the engine made, and that is ours from now on."""
        shop = cls.__new__(cls)
        shop.engine, shop._library, shop.pointer = engine, engine.library, pointer
        return shop

    def __del__(self):
        if getattr(self, "pointer", None) and not hasattr(self, "_game"):
            self._library.shop_free(self.pointer)

    @property
    def done(self) -> bool:
        return bool(self.state()[9])

    @property
    def choices(self) -> int:
        """That chance made."""
        return self._library.shop_choices(self.pointer)

    def next_round(self) -> None:
        self._own()
        checked(self._library.shop_next_round(self.pointer))

    def apply(self, move: int) -> None:
        self._own()
        checked(self._library.shop_apply(self.pointer, move))

    def state(self) -> list[int]:
        """All that lasts, as `write` in state.rs lays it out."""
        return self._read(self._library.shop_state)

    def shown(self) -> list[tuple[int, ...]]:
        """Attack, health, cost, movable, pair and triple of every card."""
        return _rows(self._read(self._library.shop_shown), 6)

    def moves(self) -> list[tuple[int, ...]]:
        """What (of ACTS), which card, zone, slot and target. Cards are given by their
        place on the table, or -1, and picks by the number of the option."""
        return _rows(self._read(self._library.shop_moves), 5)

    def brawl(self, other: "FastShop", seed: int = 0) -> Result:
        """Both shops fight, and take over what that changed."""
        self._own()
        other._own()
        out = (ctypes.c_int64 * 3)()
        checked(self._library.shop_brawl(self.pointer, other.pointer, seed & MASK, out))
        return Result(None if out[0] < 0 else out[0], out[1], out[2])

    def _own(self) -> None:
        if hasattr(self, "_game"):
            raise RuntimeError("this shop belongs to a game: move there")

    def _read(self, function) -> list[int]:
        return read(function, self.pointer)


class SameLuckShop(Shop):
    """The Python shop with the luck of the compiled one."""

    def __init__(self, stock, hero=None, seed=0, name="me", health=START_HEALTH):
        luck = seed if isinstance(seed, Luck) else Luck(seed)
        super().__init__(stock, hero, luck, name, health)

    def pick(self, why, options):
        return options[self.rng.pick(len(options))]

    def offer(self, kind, slot):
        options = [p for p in self.offered(kind) if fits(self, p, slot)]
        if not options:
            return None
        weights = [1] * len(options)
        if kind == "Character":
            top = round(TOP_LEVEL_WEIGHT * WEIGHT)
            weights = [top if p.level == MAX_LEVEL else WEIGHT for p in options]
        left = self.rng.pick(sum(weights))
        for params, weight in zip(options, weights):
            if left < weight:
                return params
            left -= weight

    def treasures_offered(self, level):
        held = {item.name for item in self.zone(Zone.TREASURE).values()}
        options = [
            p for p in self.stock.of_level("Treasure", level) if p.name not in held
        ]
        return self.rng.sample(options, TREASURE_CHOICES)

    def heroes_offered(self, options):
        return self.rng.sample(options, HERO_CHOICES)


def state(shop: Shop, engine: Engine) -> list[int]:
    """What FastShop.state tells, of a shop in Python."""
    run, number, names = shop.run, engine.number, engine.names
    row = [number(shop.hero), shop.round, shop.gold, shop.level, shop.xp]
    row += [shop.health, shop.income, shop.bought]
    row += [shop.locked, shop.done, shop.spell_used, run.one_level]
    row += [run.next_gold, run.next_xp, run.cheaper, run.kills, run.consoled]
    row += [*run.offer_bonus, run.monster_attack, *run.puffs]
    row += [run.spells_cast, run.spell_discount, run.royals_upgraded, shop.moves_left]
    row += [len(shop.spells), *map(number, shop.spells)]
    for found in (run.free_spells, run.finished_quests):
        row += [len(found), *sorted(names[name] for name in found)]
    row.append(len(run.gifts))
    for gift in run.gifts:
        row += [number(gift.params), gift.level]
        row += [gift.stats is not None, *(gift.stats or (0, 0))]
    row.append(len(shop.items))
    for item in shop.items.values():
        row += [number(item.params), item.zone, item.slot, item.attack, item.health]
        row += [*item.brawl, *item.if_won, -1 if item.price is None else item.price]
        row += [item.counter, -1 if item.tribes is None else tribes(item.tribes)]
        row += [item.new, number(item.before)]
    row.append(len(shop.picks))
    for pick in shop.picks:
        row += [pick.skip_gold, len(pick.options)]
        row += [number(item.params) for item in pick.options]
    return list(map(int, row))


def shown(shop: Shop) -> list[tuple[int, ...]]:
    cards = shop.state.cards
    marks = "attack", "health", "cost", "movable", "makes_pair", "makes_triple"
    return [tuple(int(getattr(cards[id], m)) for m in marks) for id in shop.items]


def moves(shop: Shop) -> tuple[list[Move], list[tuple[int, ...]]]:
    """The legal moves, and what FastShop.moves tells of them."""
    found = legal_moves(shop.state, shop.stock.catalog)
    places = {id: n for n, id in enumerate(shop.items)}
    options = shop.picks[0].options if shop.picks else ()
    options = {item.id: n for n, item in enumerate(options)}
    rows = []
    for move in found:
        card = target = -1
        if move.card:
            card = (options if move.kind == "pick" else places)[move.card.id]
        if move.target:
            target = places[move.target.id]
        zone, slot = int(move.zone or 0), move.slot or 0
        rows.append((ACTS.index(move.kind), card, zone, slot, target))
    return found, rows


def read(function, pointer) -> list[int]:
    """What a function of the library writes about a shop or a game."""
    room = ROOM
    while True:
        out = (ctypes.c_int64 * room)()
        size = function(pointer, out, room)
        if size != NO_ROOM:
            return out[: checked(size)]
        room *= 2


def checked(size: int) -> int:
    if size < 0:
        raise RuntimeError(PROBLEMS[size])
    return size


def _rows(numbers: list[int], width: int) -> list[tuple[int, ...]]:
    return [tuple(numbers[n : n + width]) for n in range(0, len(numbers), width)]
