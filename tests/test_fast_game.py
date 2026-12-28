import random
import unittest

from brawlin import catalog
from brawlin.fast import LIBRARY, Engine
from brawlin.fast_game import FastFought, FastGame, SameLuckGame
from brawlin.fast_shop import FastShop, moves, shown, state
from brawlin.fight import Cards
from brawlin.game import MAX_ROUNDS
from brawlin.moves import moves_in
from brawlin.shop import Stock
from tests.test_capture import CATALOG as CARDS


class Different(AssertionError):
    pass


def same(slow, fast, why):
    if slow != fast:
        raise Different(f"{why}: {slow} in Python, {fast} in the engine")


class Both:
    """Plays a game in both engines and compares them at every decision."""

    def __init__(self, engine, stock, cards, players, seed, heroes=None):
        self.engine, self.players, self.round = engine, players, 0
        self.fast = FastGame(engine, seed, heroes or (), len(players))
        seats = [_Seat(self, n) for n in range(len(players))]
        self.slow = SameLuckGame(stock, cards, seats, seed, heroes)
        self.decisions, self.fights, self.ghosts = 0, 0, 0
        self.chosen: list[int] = []  # for FastGame.replay

    def play(self):
        while not self.slow.over:
            self.slow.play_round()
        self.compare_tables()
        for n in range(len(self.players)):
            self.compare_shops(n)
        if not self.fast.over:
            raise Different("only the Python game is over")
        return self

    def choose(self, n, view, found):
        if self.slow.round != self.round:
            self.round = self.slow.round
            self.compare_tables()
        self.compare_shops(n)
        _, rows = moves(self.slow.seats[n].shop)
        same(rows, self.fast.shop(n).moves(), "moves")
        move = self.players[n].choose(view, found)
        self.chosen.append(found.index(move))
        self.fast.apply(n, self.chosen[-1])
        self.decisions += 1
        return move

    def compare_shops(self, n):
        slow, fast = self.slow.seats[n].shop, self.fast.shop(n)
        same(state(slow, self.engine), fast.state(), f"shop {n}, round {self.round}")
        if not self.slow.over:
            same(shown(slow), fast.shown(), f"cards {n}, round {self.round}")
        same(slow.rng.count, fast.choices, "choices in the shop")

    def compare_tables(self):
        slow, fast = self.slow, self.fast.table()
        number = {id(seat): n for n, seat in enumerate(slow.seats)}
        same(slow.round, fast.round, "round")
        same(slow.rng.count, fast.choices, "choices")
        same(tuple(number[id(s)] for s in slow.order), fast.order, "order")
        # The engine has started the next round, which can change health.
        if self.slow.over:
            found = tuple(number[id(s)] for s in slow.standing())
            same(found, fast.standing, "standing")
        for seat, other in zip(slow.seats, fast.seats):
            same(seat.out or 0, other.out, "out")
            met = {number[id(s)]: round for s, round in seat.met.items()}
            same(tuple(met.get(n, 0) for n in range(len(slow.seats))), other.met, "met")
        fights = tuple(
            FastFought(tuple(number[id(s)] for s in f.seats), f.result, f.ghost)
            for f in slow.fights
        )
        slow.fights.clear()
        same(fights, fast.fights, "fights")
        self.fights += len(fights)
        self.ghosts += sum(f.ghost for f in fights)


class _Seat:
    def __init__(self, both, n):
        self.both, self.n = both, n

    def choose(self, state, found):
        return self.both.choose(self.n, state, found)


class Lively:
    """By chance, but buys more than it sells and ends its turn at some point."""

    LIKES = {"buy": 8, "play": 4, "pick": 9, "cast": 5, "roll": 3, "end turn": 1}

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def choose(self, state, moves):
        kinds = sorted({move.kind for move in moves} - {"lock"})
        kind = self.rng.choices(kinds, [self.LIKES.get(k, 0.5) for k in kinds])[0]
        return self.rng.choice([move for move in moves if move.kind == kind])


class Always:
    """Does the same thing whenever it can."""

    def __init__(self, kind):
        self.kind = kind

    def choose(self, state, moves):
        return next((m for m in moves if m.kind == self.kind), moves[0])


@unittest.skipUnless(LIBRARY.exists() and CARDS.exists(), "no engine or no card catalog")
class FastGameTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = catalog.load(CARDS)
        cls.stock, cls.cards = Stock(cls.catalog), Cards(cls.catalog)
        cls.engine = Engine(cls.catalog)

    def both(self, players, seed, heroes=None):
        tables = self.engine, self.stock, self.cards
        return Both(*tables, players, seed, heroes).play()

    def test_games_are_the_same(self):
        ghosts = 0
        for seed in range(6):
            both = self.both([Lively(f"{seed} {n}") for n in range(8)], seed)
            ghosts += both.ghosts
            again = FastGame(self.engine, seed)
            self.assertEqual(again.replay([*both.chosen, 0]), len(both.chosen))
            self.assertEqual(again.table(), both.fast.table())
        self.assertGreater(ghosts, 0)

    def test_given_heroes_and_fewer_players(self):
        names = "Skip, the Time Skipper", "Puffy", "Krampus", "Peter Pants"
        heroes = [next(h for h in self.stock.pool["Hero"] if h.name == n) for n in names]
        self.both([Lively(n) for n in range(4)], 5, heroes)

    def test_heroes_with_rules_of_their_own(self):
        names = "The Fates", "Mordred", "Mad Catter", "Mihri, King Lion", "Apocalypse"
        names += "The Sphinx", "Mask", "The Fates"
        heroes = [next(h for h in self.stock.pool["Hero"] if h.name == n) for n in names]
        for seed in (20, 21):
            self.both([Lively(f"{seed} {n}") for n in range(8)], seed, heroes)

    def test_a_turn_and_a_game_come_to_an_end(self):
        both = self.both([Always("lock"), Always("end turn")], 1)
        self.assertEqual(both.slow.round, MAX_ROUNDS)
        # One locks until the time is up, the other ends its turns at once.
        most = sum(moves_in(number) + 1 for number in range(1, MAX_ROUNDS + 1))
        self.assertEqual(both.decisions, most)

    def test_everyone_can_move_at_once(self):
        game, orders = FastGame(self.engine, 3), FastGame(self.engine, 3)
        self.assertEqual(len(game.waiting), 8 - ("Skip" in str(self.heroes(game))))
        for _ in range(3):
            for seat in game.waiting:
                game.apply(seat, 0)
            for seat in reversed(orders.waiting):
                orders.apply(seat, 0)
        self.assertEqual(game.table(), orders.table())
        self.assertEqual(game.table().round, 4)

    def heroes(self, game):
        numbers = [game.shop(n).state()[0] for n in range(game.players)]
        return [self.catalog[self.engine.templates[n]].name for n in numbers]

    def test_a_copy_goes_its_own_way(self):
        game = FastGame(self.engine, 7)
        before = game.table(), [game.shop(n).state() for n in range(8)]
        one, other, third = game.copy(1), game.copy(1), game.copy(2)
        self.assertEqual([one.shop(n).state() for n in range(8)], before[1])
        ends = []
        for copy in (one, other, third):
            seat = copy.waiting[0]
            rolls = [n for n, m in enumerate(copy.shop(seat).moves()) if m[0] == 2]
            copy.apply(seat, rolls[0])
            ends.append(copy.shop(seat).state())
        self.assertEqual(ends[0], ends[1])
        self.assertNotEqual(ends[0], ends[2])
        after = game.table(), [game.shop(n).state() for n in range(8)]
        self.assertEqual(after, before)

    def test_a_player_can_get_another_shop(self):
        def end(game):
            while not game.over:
                game.apply(game.waiting[0], 0)
            return game.table(), [game.shop(n).state() for n in range(8)]

        games = [FastGame(self.engine, 5) for _ in range(3)]
        for game in games:
            for _ in range(20):  # some rounds
                game.apply(game.waiting[0], 0)
        same, other, plain = games
        same.put(3, FastShop(self.engine, numbers=same.shop(3).state(), seed=9))
        self.assertEqual(end(same), end(plain))  # also the luck is the same
        numbers = other.shop(3).state()
        numbers[2] += 5  # gold
        others = [other.shop(n).state() for n in range(8) if n != 3]
        other.put(3, FastShop(self.engine, numbers=numbers))
        self.assertEqual(other.shop(3).state(), numbers)
        self.assertEqual([other.shop(n).state() for n in range(8) if n != 3], others)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            other.put(8, FastShop(self.engine, numbers=numbers))

    def test_mistakes_are_refused(self):
        game = FastGame(self.engine, 1)
        seat = game.waiting[0]
        for wrong in ((seat, 999), (8, 0)):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                game.apply(*wrong)
        game.apply(seat, 0)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            game.apply(seat, 0)  # it has ended its turn
        with self.assertRaisesRegex(RuntimeError, "belongs to a game"):
            game.shop(seat).apply(0)
        with self.assertRaises(IndexError):
            game.shop(8)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            FastGame(self.engine, 1, players=3)


if __name__ == "__main__":
    unittest.main()
