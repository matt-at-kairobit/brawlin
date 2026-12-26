"""A whole game in memory: eight players, shop and fights, until one is left.

    game = Game(Stock(catalog), Cards(catalog), [bot] * 8, random.Random(1))
    for seat in game.play():      # the winner first
        print(seat.place, seat.shop.hero.name, seat.out)

A player is anything with the `choose(state, moves)` of the bots. Each needs its own,
since the bots remember things from move to move. How the server pairs players and
gives places was measured in recorded games: see docs/game.md.
"""

import random
from collections.abc import Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Protocol

from .abilities import covered
from .catalog import CardParams
from .fight import Cards, Fight, Result, Side, unknown
from .moves import Move, legal_moves
from .shop import Shop, Stock
from .shop_cards import NOT_HANDLED
from .state import GameState

MAX_MOVES = 300  # in one round; then the time is up
MAX_ROUNDS = 40  # then health decides


class Player(Protocol):
    def choose(self, state: GameState, moves: list[Move]) -> Move: ...


@dataclass(eq=False)
class Seat:
    shop: Shop
    player: Player
    met: dict["Seat", int] = field(default_factory=dict)  # the last round we fought
    out: int | None = None  # the round that knocked us out
    place: int | None = None  # 1 for the winner, once the game is over

    @property
    def alive(self) -> bool:
        return self.out is None


@dataclass(frozen=True)
class Fought:
    round: int
    seats: tuple[Seat, Seat]
    result: Result
    ghost: bool  # the second one was out already


class Game:
    shop = Shop

    def __init__(
        self,
        stock: Stock,
        cards: Cards,
        players: Sequence[Player],
        rng: random.Random | None = None,
        heroes: Sequence[CardParams] | None = None,
    ):
        """Without `heroes`, everyone gets a different one that the engines know."""
        if len(players) < 2 or len(players) % 2:
            raise ValueError("a game needs an even number of players")
        self.stock, self.cards = stock, cards
        self.rng = rng or random.Random()
        heroes = heroes or self.rng.sample(playable(stock), len(players))
        self.seats = [
            Seat(self.shop(stock, hero, self._chance(), f"player-{n}", hero.health), player)
            for n, (hero, player) in enumerate(zip(heroes, players, strict=True), 1)
        ]
        self.order = self.rng.sample(self.seats, len(self.seats))
        self.round = 0
        self.fights: list[Fought] = []

    def _chance(self) -> random.Random:
        """Its own for every shop, so that one player's moves do not change what the
        others are offered."""
        return random.Random(self.rng.getrandbits(64))

    @property
    def alive(self) -> list[Seat]:
        return [seat for seat in self.seats if seat.alive]

    @property
    def over(self) -> bool:
        return len(self.alive) <= 1 or self.round >= MAX_ROUNDS

    def play(self) -> list[Seat]:
        """Play to the end. Returns everyone, the winner first."""
        while not self.over:
            self.play_round()
        return self.places()

    def play_round(self) -> None:
        self.round += 1
        for seat in self.alive:
            self.visit_shop(seat)
        for one, other in self.pairs():
            self.fight(one, other)
        for seat in self.alive:
            if seat.shop.health <= 0:
                seat.out = self.round

    def visit_shop(self, seat: Seat) -> None:
        shop = seat.shop
        if shop.round >= self.round:  # Skip, the Time Skipper sits out round 1
            return
        shop.next_round()
        for _ in range(MAX_MOVES):
            if shop.done:
                return
            moves = legal_moves(shop.state, self.stock.catalog)
            shop.apply(seat.player.choose(shop.state, moves))

    def copy(self, players: Sequence[Player | None], rng: random.Random) -> "Game":
        """The same game from here on, with other players and other chances. Its list of
        fights starts empty. Only between two rounds."""
        shared = [self.stock, self.cards, *self.stock.catalog.values()]
        memo = {id(thing): thing for thing in shared}
        memo |= {id(seat.player): None for seat in self.seats}
        memo[id(self.rng)], memo[id(self.fights)] = rng, []
        new = deepcopy(self, memo)
        for seat, player in zip(new.seats, players, strict=True):
            seat.player, seat.shop.rng = player, new._chance()
        return new

    # Fights

    def fight(self, one: Seat, other: Seat) -> None:
        """Only the first can be knocked out, or both: a ghost comes second."""
        sides = one.shop.side(), other.shop.side()
        result = self.brawl(*sides)
        self.fights.append(Fought(self.round, (one, other), result, not other.alive))
        for index, seat in enumerate((one, other)):
            seat.met[(other, one)[index]] = self.round
            if seat.alive:
                won = None if result.winner is None else result.winner == index
                seat.shop.fought(sides[index], sides[1 - index], won, result.damage)

    def brawl(self, ours: Side, theirs: Side) -> Result:
        return Fight(self.cards, ours, theirs, self.rng).run()

    def pairs(self) -> list[tuple[Seat, Seat]]:
        """Who fights whom this round.

        Everyone meets everyone else in turn. Once players are out, those who have not
        met for the longest time meet. If their number is odd, someone fights the board
        of the one who went out last.
        """
        living = [seat for seat in self.order if seat.alive]
        if len(living) == len(self.order):
            return self._in_turn()
        if len(living) % 2:
            living.append(self.standing()[len(living)])
        self.rng.shuffle(living)
        chosen = min(_matchings(living), key=self._how_recent)
        # The ghost comes second.
        return [(a, b) if a.alive else (b, a) for a, b in chosen]

    def _in_turn(self) -> list[tuple[Seat, Seat]]:
        """The usual timetable: one stays put, the others move along."""
        first, *others = self.order
        turn = (self.round - 1) % len(others)
        circle = [first, *others[turn:], *others[:turn]]
        half = len(circle) // 2
        return list(zip(circle[:half], reversed(circle[half:])))

    def _how_recent(self, pairs: Sequence[tuple[Seat, Seat]]) -> float:
        """Meeting again soon counts far more than meeting again later."""
        return sum(2.0 ** (one.met.get(other, 0) - self.round) for one, other in pairs)

    # The end

    def standing(self) -> list[Seat]:
        """Best first. Those who went out in the same round are ranked by health."""
        return sorted(
            self.order,
            key=lambda seat: (seat.out or MAX_ROUNDS + 1, seat.shop.health),
            reverse=True,
        )

    def places(self) -> list[Seat]:
        order = self.standing()
        for place, seat in enumerate(order, 1):
            seat.place = place
        return order

    def unknown(self) -> set[str]:
        """Cards on the table that the engines do not play out in full."""
        found = set()
        for seat in self.seats:
            found |= seat.shop.unknown | unknown(seat.shop.side())
        return found


def playable(stock: Stock) -> list[CardParams]:
    """Heroes that both engines know."""
    heroes = stock.pool["Hero"]
    return [h for h in heroes if covered(h) and h.name not in NOT_HANDLED]


def _matchings(seats: Sequence[Seat]) -> Iterator[list[tuple[Seat, Seat]]]:
    if not seats:
        yield []
        return
    first, *others = seats
    for index, other in enumerate(others):
        for rest in _matchings(others[:index] + others[index + 1 :]):
            yield [(first, other), *rest]
