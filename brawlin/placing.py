"""Where characters should stand, found out by fighting: the teacher of a network that
places them at once.

    board = units(shop)                      # rows of tokens(shop...).things
    found = search(shop, rivals, seed=1)     # shops of others in the same round
    found.best                               # who stands in each slot, or -1
    found.gain                               # over how they stand now, on fresh luck

An arrangement has a number for each of the 7 slots: which character stands there, by its
place among those on the board, or -1 for nobody. What it is worth is the share of fights
won minus the share lost. All arrangements meet the same rivals with the same luck, so
that small differences show. See docs/placing.md.
"""

import ctypes
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from . import catalog
from .fast import MASK, Engine
from .fast_game import FastGame
from .fast_player import Mind, Turn
from .fast_shop import FastShop, checked
from .learned import TRAINED, shipped
from .protocol import Zone
from .tokens import AT, ITEM, KINDS, PLAYER, THING, cards_at, tokens

SLOTS = 7
FIRST = 40  # fights for each arrangement that is tried at first
SECOND = 160  # for those that did well, and what is like them
LAST = 800  # for the best few and the one they stand in, with fresh luck
RANDOM = 60  # arrangements out of nowhere
KEEP = 4
THINGS = 16  # the most that `seen` tells of
SEEN = "board", "hero", "treasure", "cast"
MATTERS = "round", "level", "monster attack"  # of the player's numbers
TABLES = 3  # games at once, whose players are each other's rivals
RIVALS = 20  # for a board
LOOSE = 0.1  # of the decisions, in every other game, are left to chance
SHARE = 0.5  # of the boards are used, as those of a game are much alike
TRIES = 80  # arrangements of a board to learn from


@dataclass(frozen=True)
class Found:
    layouts: np.ndarray  # all that were tried, 7 numbers each
    worth: np.ndarray
    fights: np.ndarray  # that say so
    now: np.ndarray  # how they stood
    best: np.ndarray
    gain: float
    before: float  # what it was worth to stand as they did, on the same luck


def units(shop: FastShop) -> np.ndarray:
    """The characters on the board, as rows of `things` in tokens.py."""
    things = tokens(shop.state(), shop.shown(), shop.engine).things
    return things[things[:, 0] == KINDS.index("board")]


def standing(board: np.ndarray) -> np.ndarray:
    layout = np.full(SLOTS, -1)
    layout[board[:, AT["slot"]]] = np.arange(len(board))
    return layout


def worth(
    shop: FastShop, rivals: Sequence[FastShop], layouts: np.ndarray, seed: int, times: int
) -> np.ndarray:
    """Of each arrangement, in `times` fights against each rival."""
    layouts = np.ascontiguousarray(layouts, np.int64).reshape(-1, SLOTS)
    pointers = (ctypes.c_void_p * len(rivals))(*(rival.pointer for rival in rivals))
    out = np.empty(len(layouts))
    checked(
        shop.engine.library.shop_places(
            shop.pointer, pointers, len(rivals),
            layouts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), len(layouts),
            seed & MASK, times, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )  # fmt: skip
    return out


def swaps(layout: np.ndarray) -> np.ndarray:
    """All that differ by one swap, also with an empty slot."""
    pairs = [p for p in combinations(range(SLOTS), 2) if max(layout[list(p)]) >= 0]
    found = np.tile(layout, (len(pairs), 1))
    for row, (one, other) in zip(found, pairs, strict=True):
        row[[one, other]] = row[[other, one]]
    return found


def search(shop: FastShop, rivals: Sequence[FastShop], seed: int) -> Found:
    """Try many arrangements a little, and the promising ones more."""
    now, rng = standing(units(shop)), np.random.default_rng(seed)
    tried: dict[tuple, tuple[float, int]] = {}

    def fights(wanted: int) -> int:
        return max(1, round(wanted / len(rivals)))

    def attempt(layouts: np.ndarray, wanted: int, luck: int) -> tuple:
        layouts = np.unique(layouts, axis=0)
        times = fights(wanted)
        points = worth(shop, rivals, layouts, seed + luck, times)
        for layout, value in zip(map(tuple, layouts.tolist()), points, strict=True):
            tried[layout] = value, times * len(rivals)
        return layouts[np.argsort(-points)], points

    chance = np.array([rng.permutation(now) for _ in range(RANDOM)])
    order, _ = attempt(np.concatenate([now[None], swaps(now), chance]), FIRST, 1)
    near = [order[: 3 * KEEP], *map(swaps, order[:2])]
    order, _ = attempt(np.concatenate(near), SECOND, 2)
    near = [order[: 2 * KEEP], swaps(order[0])]
    order, _ = attempt(np.concatenate(near), SECOND, 3)
    few = np.concatenate([now[None], order[:KEEP]])
    # The best is chosen on one luck and measured on another, or it would look too good.
    chosen = few[np.argmax(worth(shop, rivals, few, seed + 4, fights(LAST)))]
    before, after = worth(shop, rivals, np.stack([now, chosen]), seed + 5, fights(LAST))
    for layout, value in ((now, before), (chosen, after)):
        tried[tuple(layout.tolist())] = value, fights(LAST) * len(rivals)
    return Found(
        np.array(list(tried)), np.array([value for value, _ in tried.values()]),
        np.array([count for _, count in tried.values()]), now, chosen,
        float(after - before), float(before),
    )  # fmt: skip


# Boards to learn from


def plain(shop: FastShop) -> tuple[FastShop, np.ndarray]:
    """The same shop with the characters in an order that only depends on who they are,
    and how they stood. What the network sees must not tell how they stand now."""
    state = shop.state()
    start, wide = cards_at(state)
    rows = [start + n * wide for n in range(state[start - 1])]
    rows = [row for row in rows if state[row + 1] == Zone.CHARACTER]
    slot = 2 + ITEM.index("slot")
    layout = np.full(SLOTS, -1)
    layout[[state[row + slot] for row in rows]] = np.arange(len(rows))
    rest = range(slot + 1, wide)
    order = sorted(rows, key=lambda row: (state[row], *(state[row + n] for n in rest)))
    for place, row in enumerate(order):
        state[row + slot] = place
    return FastShop(shop.engine, numbers=state), layout


def seen(shop: FastShop) -> tuple[np.ndarray, np.ndarray]:
    """What the network is told of a shop as `plain` makes it: the player, and THINGS
    things with the characters first, in the order that arrangements count them: that of
    the shop's cards, which `plain` does not change."""
    found = tokens(shop.state(), shop.shown(), shop.engine)
    player = np.where(np.isin(PLAYER, MATTERS), found.player, 0)
    kinds = found.things[:, 0]
    parts = [kinds == KINDS.index(kind) for kind in SEEN]
    rows = np.concatenate([found.things[part] for part in parts])[:THINGS]
    things = np.zeros((THINGS, len(THING)), np.int32)
    things[: len(rows)] = rows
    return player, things


@dataclass(frozen=True)
class Lessons:
    """Boards, and what some arrangements of each were worth."""

    player: np.ndarray
    things: np.ndarray
    layouts: np.ndarray  # TRIES for each; the first is how they stood
    worth: np.ndarray

    def __len__(self) -> int:
        return len(self.player)

    def take(self, chosen) -> "Lessons":
        return Lessons(*(getattr(self, name)[chosen] for name in self.__dict__))

    @classmethod
    def of(cls, kept: Sequence[tuple]) -> "Lessons | None":
        return cls(*map(np.stack, zip(*kept, strict=True))) if kept else None

    @classmethod
    def joined(cls, parts: Sequence["Lessons"]) -> "Lessons":
        names = cls.__dataclass_fields__
        return cls(*(np.concatenate([getattr(p, name) for p in parts]) for name in names))


_mind = None  # in each process


def prepare(cards: str | Path) -> None:
    global _mind
    _mind = Mind(Engine(catalog.load(cards)), shipped(TRAINED))


def rounds(seed: int):
    """Yields what everyone brings to the fights of each round, in some games at once:
    shops as they are when the turn ends, placed by our rules."""
    rng = np.random.default_rng(seed)
    games = [FastGame(_mind.engine, int(rng.integers(1 << 62))) for _ in range(TABLES)]
    while playing := [game for game in games if not game.over]:
        found: dict[int, list[FastShop]] = {}
        for game in playing:
            now = game.table().round
            loose = LOOSE * (games.index(game) % 2)
            for seat in game.waiting:
                shop, turn = game.shop(seat), Turn(_mind)
                while True:
                    if loose and not turn.ending(shop) and rng.random() < loose:
                        options = len(turn.options(shop))
                        move = turn.take(shop, int(rng.integers(options)))
                    else:
                        move = turn.choose(shop)
                    ends = shop.moves()[move][0] == 0
                    if ends:
                        numbers = shop.state()
                        found.setdefault(now, []).append(
                            FastShop(_mind.engine, numbers=numbers)
                        )
                    game.apply(seat, move)
                    if ends or seat not in game.waiting or game.table().round != now:
                        break
        yield from found.items()


def lessons(
    seeds: Sequence[int],
    propose: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    fights: int = FIRST,
) -> tuple[Lessons | None, int]:
    """From some games for each seed, and how many the engine could not finish.
    `propose` may add arrangements to try, for a player and things as `seen`."""
    kept, failed = [], 0
    for seed in seeds:
        rng = np.random.default_rng([seed, 1])
        try:
            for _, shops in rounds(seed):
                kept += taught(shops, rng, propose, fights)
        except RuntimeError:  # of the engine, about a rule it does not manage
            failed += 1
    return Lessons.of(kept), failed


def taught(shops: Sequence[FastShop], rng, propose=None, fights: int = FIRST) -> list:
    """Lessons, not joined yet, from what some players bring to the fights of a round."""
    chosen = np.flatnonzero(rng.random(len(shops)) < SHARE)
    found = [_lesson(shops, n, rng, propose, fights) for n in chosen]
    return [lesson for lesson in found if lesson]


def some_rivals(shops: Sequence[FastShop], n: int, rng) -> list[FastShop]:
    others = [shop for m, shop in enumerate(shops) if m != n]
    chosen = rng.permutation(len(others))[:RIVALS]
    return [others[m] for m in chosen]


def _lesson(shops, n: int, rng, propose, fights: int) -> tuple | None:
    shop, now = plain(shops[n])
    rivals = some_rivals(shops, n, rng)
    if (now >= 0).sum() < 2 or len(rivals) < 5:
        return None
    player, things = seen(shop)
    tries = [now[None], swaps(now)]
    if propose:
        tries.append(propose(player, things))
    tries = np.concatenate(tries)
    chance = [rng.permutation(now) for _ in range(max(0, TRIES - len(tries)))]
    tries = np.concatenate([tries, np.array(chance).reshape(-1, SLOTS)])[:TRIES]
    times = max(1, round(fights / len(rivals)))
    points = worth(shop, rivals, tries, int(rng.integers(1 << 62)), times)
    return player, things, tries.astype(np.int8), points.astype(np.float32)
