import random
import unittest

from brawlin import catalog
from brawlin.fast import LIBRARY, Engine, Luck
from brawlin.fast_game import FastGame
from brawlin.fast_shop import FastShop, SameLuckShop, moves, state
from brawlin.fight import Cards
from brawlin.protocol import Zone
from brawlin.shop import Stock
from tests.test_capture import CATALOG as CARDS
from tests.test_fast_game import Both, Different

try:
    import numpy as np

    from brawlin.fast_player import Mind, Turn
    from brawlin.learned import TRAINED, LearnedPolicy, Model, favourite, shipped
except ImportError:
    np, LearnedPolicy = None, object

CLOSE = 1e-4  # the engine adds up in another order, in half precision
ROOM = {Zone.TREASURE: 3, Zone.CHARACTER: 7, Zone.HAND: 4}


class Watched(LearnedPolicy):
    """Keeps what its last decision was made from."""

    seen = None

    def _decide(self, state, found, view, chances):
        self.seen = view, chances
        return super()._decide(state, found, view, chances)


class Twin:
    """The player in both engines, compared at every decision."""

    def __init__(self, cards, mind, model):
        self.slow, self.fast = Watched(cards, random.Random(1), model), Turn(mind)
        self.decisions = self.furthest = 0

    def choose(self, view, found, shop):
        """The move, once both agree on it. `shop` is the compiled one."""
        self.slow.seen = None
        thought = self.fast.think(shop)  # before it remembers what it chose
        move, number = self.slow.choose(view, found), self.fast.choose(shop)
        if self.slow.seen:
            self.compare(*self.slow.seen, thought)
        if found.index(move) != number:
            raise Different(f"{move} in Python, {found[number]} in the engine")
        self.decisions += 1
        return move

    def compare(self, view, chances, thought):
        other = thought.view
        if view.bags != other.bags:
            raise Different(f"bags: {view.bags} in Python, {other.bags} in the engine")
        for name in ("state", "options", "cards", "targets"):
            one, two = getattr(view, name), getattr(other, name)
            if one.shape != two.shape:
                raise Different(f"{name}: {one.shape}, {two.shape} in the engine")
            if not np.allclose(one, two, 1e-6, 1e-6):
                at = np.argwhere(~np.isclose(one, two, 1e-6, 1e-6))[:3].tolist()
                pairs = [(one[tuple(a)], two[tuple(a)]) for a in at]
                raise Different(f"{name} {at}: {pairs}")
        self.furthest = max(self.furthest, np.abs(chances - thought.chances).max())
        if self.furthest > CLOSE:
            raise Different(f"chances: {self.furthest} apart")


class Seated:
    """A Twin for Both, which plays the game in both engines."""

    def __init__(self, twin):
        self.twin, self.both, self.n = twin, None, None

    def choose(self, view, found):
        return self.twin.choose(view, found, self.both.fast.shop(self.n))


def play(engine, stock, cards, minds, seed):
    """A game between twins with these minds, given as (Mind, Model)."""
    twins = [Twin(engine.catalog, *minds[n % len(minds)]) for n in range(8)]
    seats = [Seated(twin) for twin in twins]
    both = Both(engine, stock, cards, seats, seed)
    for n, seat in enumerate(seats):
        seat.both, seat.n = both, n
    return both.play(), twins


def some_shop(stock, rng):
    """A made-up table, with things that hardly come up in games."""
    shop = SameLuckShop(stock, None)
    shop.hero, shop.level = rng.choice(stock.pool["Hero"]), rng.randint(2, 6)
    shop.round, shop.health = rng.randint(1, 15), rng.randint(1, 40)
    shop.run.next_gold = rng.choice((0, 0, 20))
    characters = [p for p in stock.catalog.values() if p.type == "Character"]
    if rng.random() < 0.2:  # she has a rule of her own for who stands in front of her
        yaga = [p for p in characters if p.name == "Baba Yaga"]
        characters = [p for p in characters if "Slay" in p.keywords] + 3 * yaga
    for zone, slots in ROOM.items():
        for slot in rng.sample(range(slots), rng.choice((slots, rng.randint(0, slots)))):
            kind = "Treasure" if zone == Zone.TREASURE else "Character"
            if zone == Zone.HAND and rng.random() < 0.5:
                kind = "Spell"
            pool = characters if kind == "Character" else stock.pool[kind]
            item = shop.add(rng.choice(pool), zone, slot)
            if kind == "Spell":
                item.price = 0
            elif kind == "Character":
                item.attack += rng.choice((0, 0, rng.randint(0, 30)))
                item.health += rng.choice((0, 0, rng.randint(0, 30)))
                if rng.random() < 0.2:
                    tribes = ("Good", "Evil", "Royal", "Dwarf", "Animal")
                    item.tribes = frozenset(rng.sample(tribes, 2))
    return shop


def rich_shops(engine, stock, seed):
    """A made-up table with far more gold than there is time for, in both engines."""
    slow = some_shop(stock, random.Random(seed))
    slow.run.next_gold = 1000
    fast = FastShop(engine, seed=seed, numbers=state(slow, engine))
    slow.rng = Luck(seed)
    slow.next_round()
    fast.next_round()
    return slow, fast


def play_some_shop(engine, stock, mind, model, seed, count=15):
    slow = some_shop(stock, random.Random(seed))
    fast = FastShop(engine, seed=seed, numbers=state(slow, engine))
    slow.rng = Luck(seed)
    slow.next_round()
    fast.next_round()
    twin = Twin(engine.catalog, mind, model)
    for _ in range(count):
        found, _ = moves(slow)
        if not found:
            break
        move = twin.choose(slow.state, found, fast)
        slow.apply(move)
        fast.apply(found.index(move))
    return twin


@unittest.skipIf(np is None, "no numpy")
@unittest.skipUnless(LIBRARY.exists() and CARDS.exists(), "no engine or no card catalog")
class FastPlayerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = catalog.load(CARDS)
        cls.stock, cls.cards = Stock(cls.catalog), Cards(cls.catalog)
        cls.engine = Engine(cls.catalog)
        models = shipped(TRAINED), shipped()
        cls.minds = [(Mind(cls.engine, model), model) for model in models]

    def test_a_game_is_the_same(self):
        both, twins = play(self.engine, self.stock, self.cards, self.minds, 1)
        self.assertGreater(sum(twin.decisions for twin in twins), 500)
        self.assertTrue(both.fast.over)

    def test_made_up_tables_are_the_same(self):
        for seed in range(120):
            mind = self.minds[seed % 2]
            play_some_shop(self.engine, self.stock, *mind, seed)

    def test_with_too_much_gold_it_still_ends_its_turn_in_time(self):
        for seed in range(12):
            slow, fast = rich_shops(self.engine, self.stock, seed)
            twin, short = Twin(self.catalog, *self.minds[0]), 0
            while slow.moves_left and not slow.done:
                found, _ = moves(slow)
                short += slow.moves_left <= len(slow.state.board) + 2
                move = twin.choose(slow.state, found, fast)
                if short > 1 and not slow.picks:
                    self.assertIn(move.kind, ("reposition", "end turn"))
                slow.apply(move)
                fast.apply(found.index(move))
                self.assertEqual(state(slow, self.engine), fast.state())
            self.assertTrue(slow.done)
            self.assertGreater(twin.decisions, 14)

    def test_it_can_finish_a_game(self):
        mind, _ = self.minds[0]
        game, again = FastGame(self.engine, 5), FastGame(self.engine, 5)
        count = mind.finish(game)
        self.assertTrue(game.over)
        turns, played = [Turn(mind) for _ in range(8)], 0
        while waiting := again.waiting:
            for seat in waiting:
                again.apply(seat, turns[seat].choose(again.shop(seat)))
                played += 1
        self.assertEqual((again.table(), played), (game.table(), count))

    def test_it_can_take_any_option(self):
        mind, _ = self.minds[0]
        games = FastGame(self.engine, 5), FastGame(self.engine, 5)
        turns = [[Turn(mind) for _ in range(8)] for _ in games]
        for _ in range(300):
            seat = games[0].waiting[0]
            (one, other), shops = (t[seat] for t in turns), [g.shop(seat) for g in games]
            if other.ending(shops[1]):
                move = other.choose(shops[1])
            else:
                thought = other.think(shops[1])
                best = favourite(thought.view, thought.chances)
                move = other.take(shops[1], best)
            self.assertEqual(one.choose(shops[0]), move)
            for game in games:
                game.apply(seat, move)
        game = FastGame(self.engine, 5)
        turn, shop = Turn(mind), game.shop(0)
        count = len(turn.think(shop).chances)
        moves = {Turn(mind).take(shop, option) for option in range(count)}
        self.assertEqual(len(moves), count)

    def test_a_network_that_does_not_fit_is_refused(self):
        weights = dict(self.minds[0][1].network.weights)
        weights["state"] = weights["state"][1:]
        network = type(self.minds[0][1].network)(weights)
        with self.assertRaisesRegex(ValueError, "other things"):
            Mind(self.engine, Model(self.minds[0][1].names, network, {}))


if __name__ == "__main__":
    unittest.main()
