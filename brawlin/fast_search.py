"""What each option is worth, tried out in the compiled engine.

    search = Search(engine)              # one for any number of threads
    turn = Turn(mind)                    # a player of fast_player.py
    thought = turn.think(shop)           # its options, with their chances
    values = search.values(turn, shop, worlds=[1, 2, 3, 4])   # a row for each option
    best = values.mean(axis=1).argmax()

A try plays the option, lets the small network finish the turn, fights the board of a
rival and asks the judge about the start of the next round, as in ahead.py. All options
get the same worlds: the same rivals, the same luck in the fight, and the same new cards
as long as they use chance in the same way. The shop stays as it is. A `finisher` with
other weights can finish the turns: it knows the same options, in the same order.

`SameLuckLook` does the same in Python, to compare. See docs/fast-engine.md.
"""

import ctypes
from collections.abc import Sequence
from copy import deepcopy

import numpy as np

from .ahead import LookAhead, Rivals, judge
from .fast import MASK, PROBLEMS, Engine, Luck, SameLuck
from .fast_player import STATE, Mind, Turn
from .fast_shop import FastShop, checked
from .learned import BAGS, Option
from .moves import BOARD_SLOTS
from .shop import Shop, Stock

TABLES = "state", "cards", "bias", "second", "second bias", "guess", "middle"
SLOTS = len(BOARD_SLOTS)
MOST = 1024  # options of a decision; there are hardly ever 100


class Search:
    def __init__(self, engine: Engine, critic=None, rivals: Rivals | None = None):
        """With the critic and the boards of `ahead`, unless others are given."""
        self.engine, self._library = engine, engine.library
        w = (critic or judge()).weights
        rivals = rivals or Rivals.load(Stock(engine.catalog))
        bags, self.vocabulary, wide = w["cards"].shape
        if w["state"].shape != (STATE, wide) or bags != len(BAGS):
            raise ValueError("the engine shows a judge other things than this one knows")
        weights = np.concatenate([w[name].ravel() for name in TABLES]).astype(np.float32)
        numbers = [len(rivals.boards), *map(len, rivals.boards)]
        for boards in rivals.boards:
            for board in boards:
                numbers += engine.written(rivals.made(board))
        numbers, ends = np.array(numbers, np.int64), np.array(rivals.ends, np.float64)
        self.pointer = self._library.search_new(
            engine.cards, _at(weights, ctypes.c_float), len(weights), self.vocabulary,
            wide, _at(numbers, ctypes.c_int64), len(numbers),
            _at(ends, ctypes.c_double), len(ends),
        )  # fmt: skip
        if not self.pointer:
            raise RuntimeError(PROBLEMS[-1])

    def __del__(self):
        if getattr(self, "pointer", None):
            self._library.search_free(self.pointer)

    def values(
        self,
        turn: Turn,
        shop: FastShop,
        worlds: Sequence[int],
        options: Sequence[int] = (),
        rounds: int = 1,
        finisher: Mind | None = None,
    ) -> np.ndarray:
        """The value of each option in each world, in the reward of the training.

        `options` are rows of turn.think(shop); without any, all are tried. A world is a
        seed. `rounds` are played before the judge is asked, this one included."""
        if turn.mind.vocabulary > self.vocabulary:
            raise ValueError("the player knows cards that the judge does not")
        return self._run(turn, shop, worlds, options, rounds, None, finisher)

    def ends(
        self,
        turn: Turn,
        shop: FastShop,
        worlds: Sequence[int],
        options: Sequence[int] = (),
        rounds: int = 1,
        finisher: Mind | None = None,
    ) -> list[list[FastShop | float]]:
        """Where each option leads in each world, for another judge: the whole shop at
        the start of the next round, or what being knocked out is worth."""
        found = (ctypes.c_void_p * ((len(options) or MOST) * len(worlds)))()
        values = self._run(turn, shop, worlds, options, rounds, found, finisher)
        places = iter(found)
        return [
            [FastShop.at(self.engine, p) if (p := next(places)) else v for v in row]
            for row in values.tolist()
        ]

    def start(
        self, turn: Turn, shop: FastShop, worlds: Sequence[int], options: Sequence[int],
        finisher: Mind | None = None,
    ) -> list["Line"]:  # fmt: skip
        """The same lines, one option after the other, that wait where only places are
        left to change."""
        mind = finisher or turn.mind
        tried = np.array(options, np.int64)
        seeds = np.array([seed & MASK for seed in worlds], np.uint64)
        out = (ctypes.c_void_p * (len(tried) * len(seeds)))()
        size = checked(self._library.search_start(
            self.pointer, mind.pointer, turn.pointer, shop.pointer,
            _at(tried, ctypes.c_int64), len(tried),
            _at(seeds, ctypes.c_uint64), len(seeds), out,
        ))  # fmt: skip
        return [Line(self, mind, pointer) for pointer in out[:size]]

    def _run(self, turn, shop, worlds, options, rounds, ends, finisher) -> np.ndarray:
        mind = finisher or turn.mind
        tried = np.array(options, np.int64)
        seeds = np.array([seed & MASK for seed in worlds], np.uint64)
        out = np.empty((len(tried) or MOST) * len(seeds), np.float64)
        size = checked(self._library.search_run(
            self.pointer, mind.pointer, turn.pointer, shop.pointer,
            _at(tried, ctypes.c_int64), len(tried), rounds,
            _at(seeds, ctypes.c_uint64), len(seeds),
            _at(out, ctypes.c_double), ends, len(out),
        ))  # fmt: skip
        return out[:size].reshape(-1, len(seeds))


class Line:
    """An option in one world, played to the end of the turn."""

    def __init__(self, search: Search, mind, pointer: int):
        self.search, self.mind, self.pointer = search, mind, pointer

    def __del__(self):
        if getattr(self, "pointer", None):
            self.search._library.line_free(self.pointer)

    @property
    def shop(self) -> FastShop:
        """Only to look at, before `finish`."""
        return FastShop.borrowed(
            self.search.engine, self, self.search._library.line_shop(self.pointer)
        )

    def place(self, layout: np.ndarray) -> None:
        """As Turn.place."""
        layout = np.array(layout, np.int64)
        if layout.shape != (SLOTS,):
            raise ValueError("an arrangement has a number for each slot")
        checked(
            self.search._library.line_place(self.pointer, _at(layout, ctypes.c_int64))
        )

    def finish(self) -> FastShop | float:
        """As in `ends`, and after that the line is used up."""
        pointer, self.pointer = self.pointer, None
        value, end = ctypes.c_double(), ctypes.c_void_p()
        library = self.search._library
        checked(library.line_finish(
            self.search.pointer, self.mind.pointer, pointer,
            ctypes.byref(value), ctypes.byref(end),
        ))  # fmt: skip
        return FastShop.at(self.search.engine, end.value) if end.value else value.value


class SameLuckLook(LookAhead):
    """Tries options in Python with the luck of the compiled engine."""

    def values(
        self, shop: Shop, found: Sequence[Option], played: dict, worlds: Sequence[int]
    ) -> np.ndarray:
        """`shop` is a SameLuckShop, and stays as it is."""
        return np.array([
            [self._line(shop, option, played, seed) for seed in worlds]
            for option in found
        ])  # fmt: skip

    def _line(self, shop: Shop, option: Option, played: dict, seed: int) -> float:
        world = Luck(seed)
        shared = [shop.stock, *shop.stock.catalog.values()]
        shop = deepcopy(shop, {id(thing): thing for thing in shared})
        shop.rng = Luck(world.getrandbits(64))
        return self.play_on(shop, option, played, world)

    def brawl(self, ours, theirs, rng):
        return SameLuck(self.cards, ours, theirs, rng.getrandbits(64)).run()


def _at(row: np.ndarray, kind):
    return row.ctypes.data_as(ctypes.POINTER(kind))
