"""The trained player, but it tries its best ideas in the engine before it chooses.

    policy = LookAhead(catalog)
    move = policy.choose(state, legal_moves(state, catalog))

When the network hesitates between a few options, each is played out in memory: the rest
of the turn, the fight against a typical board of that round, and perhaps more rounds.
The critic from training says how good the place is where that ends. See docs/ahead.md.
"""

import gzip
import json
import logging
import random
from functools import cache
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from . import shop_cards
from .catalog import CardParams
from .fight import Cards, Fight, Fighter, Result, Side
from .learned import (
    TRAINED, Batch, LearnedPolicy, Model, Option, View, options, shipped,
)  # fmt: skip
from .moves import Move, legal_moves
from .shop import Shop, Stock, shop_from
from .state import GameState

log = logging.getLogger(__name__)

JUDGE = Path(__file__).with_name("judge.npz")  # the critic
RIVALS = Path(__file__).with_name("rivals.json.gz")
MOST = 3  # options that are tried
LEAST = 0.08  # how likely the network must find an option to try it
TRIES = 16  # of each
ROUNDS = 1  # to play, this one included
SURE = 1.0  # how many standard errors better than the favourite another must be
LONGEST = 40  # moves in a turn


class Rivals:
    """Boards from league games, by round, and what it was worth to go out then."""

    def __init__(self, stock: Stock, found: dict):
        self.stock, self.boards, self.ends = stock, found["boards"], found["ends"]

    @classmethod
    def load(cls, stock: Stock, path: str | Path = RIVALS) -> "Rivals":
        with gzip.open(path, "rt", encoding="utf-8") as file:
            return cls(stock, json.load(file))

    def save(self, path: str | Path) -> None:
        text = json.dumps({"boards": self.boards, "ends": self.ends})
        Path(path).write_bytes(gzip.compress(text.encode(), mtime=0))

    def side(self, number: int, rng: random.Random) -> Side:
        """Some board of this round. Every fight needs its own, as it changes them."""
        return self.made(rng.choice(self.boards[min(number, len(self.boards)) - 1]))

    def made(self, board: list) -> Side:
        level, hero, treasures, fighters = board
        known = self.stock.by_id
        return Side(
            [
                Fighter(known[card], attack, health, slot, frozenset(tribes), full=health)
                for card, attack, health, slot, tribes in fighters
            ],
            level, [known[card] for card in treasures], hero=known.get(hero),
        )  # fmt: skip

    def end(self, number: int) -> float:
        return self.ends[min(number, len(self.ends)) - 1]


def written(side: Side) -> list:
    """A board as Rivals keeps it."""
    fighters = [
        [f.params.id, f.attack, f.health, f.slot, sorted(f.tribes)] for f in side.fighters
    ]
    treasures = [treasure.id for treasure in side.treasures]
    return [side.level, side.hero.id if side.hero else None, treasures, fighters]


class LookAhead(LearnedPolicy):
    def __init__(
        self,
        catalog: dict[int, CardParams],
        rng: random.Random | None = None,
        model: Model | None = None,
        tries: int = TRIES,
        rounds: int = ROUNDS,
        most: int = MOST,
        sure: float = SURE,
    ):
        super().__init__(catalog, rng, model or shipped(TRAINED))
        self.tries, self.rounds, self.most, self.sure = tries, rounds, most, sure
        self.stock, self.cards, self.rivals = _tables(_Same(catalog))
        self.judge = judge()
        self.follower = LearnedPolicy(catalog, self.rng, self.model)
        self.follower.encoder = self.encoder  # it remembers what cards are like
        self._cast = False  # no more spells this round
        self.looked = self.changed = 0  # how often, and how often that mattered
        self.failed = 0  # looks that the engine could not finish

    def _new_round(self, state: GameState) -> None:
        super()._new_round(state)
        self._cast = False

    def choose(self, state: GameState, moves: list[Move]) -> Move:
        move = super().choose(state, moves)
        if move.kind == "cast":
            self._cast = not shop_cards.casts_again(self.catalog[move.card.template])
        return move

    def _decide(
        self, state: GameState, found: list[Option], view: View, chances: np.ndarray
    ) -> int:
        first = self._row(view, chances)
        others = [n for n in np.argsort(-chances) if n != first and chances[n] >= LEAST]
        tried = [first, *map(int, others[: self.most - 1])]
        if len(tried) == 1:
            return first
        # The same luck for each, as far as possible.
        seeds = [self.rng.getrandbits(64) for _ in range(self.tries)]
        try:
            values = {
                n: [self.value(state, found[n], random.Random(seed)) for seed in seeds]
                for n in tried
            }
        except Exception:  # a real game can hold what the engine does not know
            self.failed += 1
            log.warning("could not look ahead in round %d", state.round, exc_info=True)
            return first
        self.looked += 1
        best, lead = first, 0.0
        for n in tried[1:]:
            ahead = [new - old for new, old in zip(values[n], values[first], strict=True)]
            certain = self.sure * stdev(ahead) / len(ahead) ** 0.5
            if mean(ahead) > max(certain, lead):
                best, lead = n, mean(ahead)
        self.changed += best != first
        return best

    def value(self, state: GameState, option: Option, rng: random.Random) -> float:
        """How well things go after this option, once, in the reward of the training."""
        shop = shop_from(state, self.stock, spell_used=self._cast)
        shop.rng, shop._ids = rng, 1 << 100  # new cards, new numbers
        return self.play_on(shop, option, self._played, rng)

    def play_on(
        self, shop: Shop, option: Option, played: dict, rng: random.Random
    ) -> float:
        """The same in a shop of its own. `played` is what went from the hand to the
        board this round, and `rng` decides about the fights."""
        follower = self.follower
        follower._new_round(shop.state)
        follower._played = dict(played)
        follower._ending = option.kind == "end turn"
        if not follower._ending:
            if option.kind == "play":
                follower._played[option.card.id] = set()
            shop.apply(option.move)
        for left in reversed(range(self.rounds)):
            self._finish_turn(shop)
            side, foe = shop.side(), self.rivals.side(shop.round, rng)
            result = self.brawl(side, foe, rng)
            won = None if result.winner is None else result.winner == 0
            shop.fought(side, foe, won, result.damage)
            if shop.health <= 0:
                return self.rivals.end(shop.round)
            shop.next_round()
        return self._judge(shop)

    def brawl(self, ours: Side, theirs: Side, rng: random.Random) -> Result:
        return Fight(self.cards, ours, theirs, rng).run()

    def _finish_turn(self, shop: Shop) -> None:
        for _ in range(LONGEST):
            if shop.done:
                return
            moves = legal_moves(shop.state, self.catalog)
            shop.apply(self.follower.choose(shop.state, moves))
        while shop.picks:
            shop.apply(legal_moves(shop.state, self.catalog)[-1])
        if not shop.done:
            moves = legal_moves(shop.state, self.catalog)
            shop.apply(next(move for move in moves if move.kind == "end turn"))

    def _judge(self, shop: Shop) -> float:
        state = shop.state
        found = options(state, legal_moves(state, self.catalog), self.follower)
        view = self.encoder.view(state, found)
        return float(self.judge.guess(Batch([view], len(self.model.names)))[0])


class _Same(dict):
    """A catalog that can be a key: the same one is the same key."""

    def __init__(self, catalog: dict):
        super().__init__(catalog)
        self.key = id(catalog)

    def __hash__(self):
        return self.key

    def __eq__(self, other):
        return self.key == other.key


@cache
def _tables(catalog: _Same) -> tuple[Stock, Cards, Rivals]:
    stock = Stock(catalog)
    return stock, Cards(catalog), Rivals.load(stock)


@cache
def judge():
    from .train import Critic

    with np.load(JUDGE, allow_pickle=False) as file:
        return Critic({name: file[name] for name in file.files})
