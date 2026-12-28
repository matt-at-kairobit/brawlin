import random
import unittest

from brawlin import catalog
from brawlin.fast import LIBRARY, Engine
from brawlin.fast_game import FastGame
from brawlin.fast_shop import FastShop, SameLuckShop, moves, state
from brawlin.fight import Cards
from brawlin.shop import Stock
from tests.test_capture import CATALOG as CARDS
from tests.test_fast_game import Both, Different
from tests.test_fast_player import Seated, Twin, rich_shops

try:
    import numpy as np

    from brawlin.fast_player import Mind, Turn
    from brawlin.fast_search import SameLuckLook, Search
    from brawlin.learned import TRAINED, shipped
    from brawlin.placing import standing, units
    from brawlin.train import Critic
except ImportError:
    np = None

CLOSE = 1e-4  # single precision, added up in another order


class Searched(Twin):
    """A Twin that also searches some of its decisions in both engines."""

    def __init__(self, cards, mind, model, search, look, share, rng, worlds=1):
        super().__init__(cards, mind, model)
        self.search, self.look, self.share = search, look, share
        self.rng, self.worlds, self.lines, self.apart = rng, worlds, 0, 0.0
        self.shop = None  # in Python
        decide, judge = self.slow._decide, look._judge
        self.reached = []  # whole states, not only what the judge sees

        def judged(shop):
            look.asking.reached.append(state(shop, look.engine))
            return judge(shop)

        if not hasattr(look, "asking"):
            look._judge = judged
        look.asking, look.engine = self, search.engine

        def watched(state, found, view, chances):
            if self.rng.random() < self.share:
                self.check(found, self.current)
            return decide(state, found, view, chances)

        self.slow._decide = watched

    def choose(self, view, found, shop):
        self.current = shop
        return super().choose(view, found, shop)

    def check(self, found, fast):
        self.look.asking = self
        rounds = self.look.rounds = self.rng.choice((1, 1, 2))
        worlds = [self.rng.getrandbits(64) for _ in range(self.worlds)]
        before = fast.state()
        compiled = self.search.values(self.fast, fast, worlds, rounds=rounds)
        if fast.state() != before:
            raise Different("the search changed the shop")
        ends, self.reached = self.search.ends(self.fast, fast, worlds, rounds=rounds), []
        python = self.look.values(self.shop, found, self.slow._played, worlds)
        if compiled.shape != python.shape:
            raise Different(f"{python.shape} in Python, {compiled.shape} in the engine")
        shops = [end for row in ends for end in row if not isinstance(end, float)]
        if [shop.state() for shop in shops] != self.reached:
            raise Different("the lines end in other places")
        apart = np.abs(compiled - python)
        self.lines += apart.size
        self.apart = max(self.apart, apart.max())
        if self.apart > CLOSE:
            option, world = np.unravel_index(apart.argmax(), apart.shape)
            raise Different(
                f"{found[option]} in world {worlds[world]} for {rounds} rounds: "
                f"{python[option, world]} and {compiled[option, world]}"
            )


def play(engine, stock, cards, mind, model, search, seed, share):
    """A game in both engines, with a search now and then."""
    rng = random.Random(seed)
    look = SameLuckLook(engine.catalog, rng, model)
    twins = [
        Searched(engine.catalog, mind, model, search, look, share, rng) for _ in range(8)
    ]
    seats = [Seated(twin) for twin in twins]
    both = Both(engine, stock, cards, seats, seed)
    for n, seat in enumerate(seats):
        seat.both, seat.n = both, n
        seat.twin.shop = both.slow.seats[n].shop
    both.play()
    return twins


@unittest.skipIf(np is None, "no numpy")
@unittest.skipUnless(LIBRARY.exists() and CARDS.exists(), "no engine or no card catalog")
class FastSearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = catalog.load(CARDS)
        cls.stock, cls.cards = Stock(cls.catalog), Cards(cls.catalog)
        cls.engine, cls.model = Engine(cls.catalog), shipped(TRAINED)
        cls.mind, cls.search = Mind(cls.engine, cls.model), Search(cls.engine)

    def shop(self, seed=1):
        game = FastGame(self.engine, seed)
        return Turn(self.mind), game.shop(game.waiting[0])

    def test_values_are_the_same_as_in_python(self):
        common = self.engine, self.stock, self.cards, self.mind, self.model, self.search
        twins = play(*common, seed=1, share=0.03)
        self.assertGreater(sum(twin.lines for twin in twins), 200)

    def test_the_time_is_up_in_a_line_too(self):
        """With gold for hundreds of moves, from the first move to the last."""
        for seed in (1, 2):
            slow, fast = rich_shops(self.engine, self.stock, seed)
            rng = random.Random(seed)
            look = SameLuckLook(self.catalog, rng, self.model)
            twin = Searched(
                self.catalog, self.mind, self.model, self.search, look, 0.1, rng
            )
            twin.shop = slow
            while slow.moves_left and not slow.done:
                found, _ = moves(slow)
                move = twin.choose(slow.state, found, fast)
                slow.apply(move)
                fast.apply(found.index(move))
            self.assertGreater(twin.lines, 0)

    def test_every_option_gets_the_same_worlds(self):
        turn, shop = self.shop()
        values = self.search.values(turn, shop, [1, 2, 3])
        self.assertEqual(values.shape, (len(turn.think(shop).chances), 3))
        some = self.search.values(turn, shop, [3, 1], options=[2, 0])
        self.assertEqual(some.tolist(), values[[2, 0]][:, [2, 0]].tolist())
        self.assertGreater(len(set(values.ravel())), 3)

    def test_someone_who_is_out_gets_a_value(self):
        stock = self.stock
        numbers = state(SameLuckShop(stock, stock.pool["Hero"][0]), self.engine)
        numbers[1], numbers[5] = 12, 1  # round and health, with an empty board
        shop = FastShop(self.engine, numbers=numbers)
        shop.next_round()
        turn = Turn(self.mind)
        ends = self.search.ends(turn, shop, [1, 2])
        self.assertEqual(ends, self.search.values(turn, shop, [1, 2]).tolist())

    def later(self, seed, rounds=6):
        """Someone with some characters, and a turn that is not over."""
        game = FastGame(self.engine, seed)
        for _ in range(rounds):
            self.mind.play_round(game)
        return Turn(self.mind), game.shop(game.waiting[0]), game

    def test_lines_that_wait_come_to_the_same(self):
        for seed in range(4):
            turn, shop, _game = self.later(seed)
            options = range(min(4, len(turn.think(shop).chances)))
            ends = self.search.ends(turn, shop, [1, 2, 3], options)
            lines = self.search.start(turn, shop, [1, 2, 3], options)
            for line, end in zip(lines, (e for row in ends for e in row), strict=True):
                other = line.finish()
                if isinstance(end, float):
                    self.assertEqual(other, end)
                else:
                    self.assertEqual(other.state(), end.state())

    def test_everyone_stands_where_they_are_told(self):
        rng, placed = np.random.default_rng(1), 0
        for seed in range(4):
            turn, shop, _game = self.later(seed)
            for line in self.search.start(turn, shop, [1, 2], [0]):
                board = units(line.shop)
                layout = rng.permutation([*range(len(board)), *[-1] * (7 - len(board))])
                line.place(layout)
                after = line.finish()
                if isinstance(after, float):
                    continue
                if units(after)[:, 1].tolist() != board[:, 1].tolist():
                    continue  # one turned into something else after the fight
                self.assertEqual(standing(units(after)).tolist(), layout.tolist())
                placed += 1
        self.assertGreater(placed, 3)

    def test_nobody_may_be_left_out(self):
        turn, shop, _game = self.later(1)
        with self.assertRaises(RuntimeError):
            turn.place(shop, [-1] * 7)
        with self.assertRaisesRegex(ValueError, "each slot"):
            turn.place(shop, [0, 1])

    def test_there_must_be_such_an_option(self):
        turn, shop = self.shop()
        with self.assertRaises(RuntimeError):
            self.search.values(turn, shop, [1], options=[999])

    def test_a_judge_that_does_not_fit_is_refused(self):
        with self.assertRaisesRegex(ValueError, "other things"):
            Search(self.engine, Critic.new(9, 291))
        small = Search(self.engine, Critic.new(49, 100))
        turn, shop = self.shop()
        with self.assertRaisesRegex(ValueError, "does not"):
            small.values(turn, shop, [1])


if __name__ == "__main__":
    unittest.main()
