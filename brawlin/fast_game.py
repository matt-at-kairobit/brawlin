"""Whole games in the compiled engine: the same as game.py, many times faster.

    game = FastGame(engine, seed=1)
    while not game.over:
        for seat in game.waiting:
            shop = game.shop(seat)      # to look at: shop.state(), shop.shown() ...
            game.apply(seat, 0)         # a move by its number in shop.moves()
    print(game.standing)                # seats, the winner first

Everyone can be asked at once, as nobody sees what the others do. The fights and the next
round follow by themselves once all are ready. `SameLuckGame` is the game in Python with
the luck of this one, to compare. See docs/fast-engine.md.
"""

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass

from .catalog import CardParams
from .fast import MASK, PROBLEMS, Engine, Luck, SameLuck
from .fast_shop import FastShop, SameLuckShop, checked, read
from .fight import Result
from .game import Game

PLAYERS = 8


@dataclass(frozen=True)
class FastSeat:
    out: int  # the round that knocked them out, or 0
    moves: int  # this round
    ready: bool
    met: tuple[int, ...]  # the last round they fought each of the others, or 0


@dataclass(frozen=True)
class FastFought:
    seats: tuple[int, int]
    result: Result
    ghost: bool  # the second one was out already


@dataclass(frozen=True)
class Table:
    """A game without the shops. Players are given by their number, from 0."""

    round: int
    over: bool
    choices: int  # that chance made, besides those in shops and fights
    order: tuple[int, ...]
    standing: tuple[int, ...]  # best first
    seats: tuple[FastSeat, ...]
    fights: tuple[FastFought, ...]  # of the last round


class FastGame:
    def __init__(
        self,
        engine: Engine,
        seed: int = 0,
        heroes: Sequence[CardParams] = (),
        players: int = PLAYERS,
        copy_of: "FastGame | None" = None,
    ):
        """Without `heroes`, everyone gets a different one that the engines know."""
        self.engine, self._library = engine, engine.library
        if copy_of:
            players = copy_of.players
            self.pointer = self._library.game_copy(copy_of.pointer, seed & MASK)
        else:
            players = len(heroes) or players
            row = (ctypes.c_int64 * len(heroes))(*map(engine.number, heroes))
            self.pointer = self._library.game_new(
                engine.cards, row, len(row), players, seed & MASK
            )
        if not self.pointer:
            raise RuntimeError(PROBLEMS[-1])
        self.players = players

    def __del__(self):
        if getattr(self, "pointer", None):
            self._library.game_free(self.pointer)

    def copy(self, seed: int) -> "FastGame":
        """The same game from here on, with other chances."""
        return FastGame(self.engine, seed, copy_of=self)

    def apply(self, seat: int, move: int) -> None:
        checked(self._library.game_apply(self.pointer, seat, move))

    def put(self, seat: int, shop: FastShop) -> None:
        """This player goes on with a copy of another shop, and with the same luck."""
        checked(self._library.game_put(self.pointer, seat, shop.pointer))

    def replay(self, moves: Sequence[int]) -> int:
        """Moves one after the other, each for the first player who has to move. The same
        seed, heroes and moves give the same game. Returns how many were used."""
        row = (ctypes.c_int64 * len(moves))(*moves)
        return checked(self._library.game_replay(self.pointer, row, len(row)))

    def shop(self, seat: int) -> FastShop:
        return FastShop.of(self.engine, self, seat)

    @property
    def over(self) -> bool:
        return self.table().over

    @property
    def standing(self) -> tuple[int, ...]:
        return self.table().standing

    @property
    def waiting(self) -> list[int]:
        """Those who have to move before the game goes on."""
        table = self.table()
        return [n for n, s in enumerate(table.seats) if not (s.ready or table.over)]

    def table(self) -> Table:
        row = iter(read(self._library.game_state, self.pointer))

        def take(count: int = self.players) -> tuple[int, ...]:
            return tuple(next(row) for _ in range(count))

        round, over, choices = take(3)
        order, standing = take(), take()
        seats = []
        for _ in range(self.players):
            out, moves, ready = take(3)
            seats.append(FastSeat(out, moves, bool(ready), take()))
        fights = []
        for one in row:
            other, winner, damage, attacks, ghost = take(5)
            result = Result(None if winner < 0 else winner, damage, attacks)
            fights.append(FastFought((one, other), result, bool(ghost)))
        return Table(
            round, bool(over), choices, order, standing, tuple(seats), tuple(fights)
        )


class SameLuckGame(Game):
    """The Python game with the luck of the compiled one."""

    shop = SameLuckShop

    def __init__(self, stock, cards, players, seed=0, heroes=None):
        super().__init__(stock, cards, players, Luck(seed), heroes)

    def _chance(self):
        return Luck(self.rng.getrandbits(64))

    def brawl(self, ours, theirs):
        return SameLuck(self.cards, ours, theirs, self.rng.getrandbits(64)).run()
