import random
import unittest

from brawlin import catalog, session
from brawlin.fast import LIBRARY, Engine
from brawlin.fast_game import FastGame
from brawlin.fast_shop import FastShop, shown, state
from brawlin.shop import Stock, shop_from
from brawlin.shop_replay import actions, turns
from tests.test_capture import CATALOG as CARDS
from tests.test_capture import RECORDINGS
from tests.test_fast_player import some_shop

try:
    import numpy as np

    from brawlin.fast_player import Mind, Turn
    from brawlin.learned import TRAINED, shipped
    from brawlin.tokens import AT, KINDS, THING, Tokens, facts, rebuilt, tidy, tokens
except ImportError:
    np = None


@unittest.skipIf(np is None, "no numpy")
@unittest.skipUnless(LIBRARY.exists() and CARDS.exists(), "no engine or no card catalog")
class TokensTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = catalog.load(CARDS)
        cls.stock, cls.engine = Stock(cls.catalog), Engine(cls.catalog)
        cls.mind = Mind(cls.engine, shipped(TRAINED))
        cls.rng = np.random.default_rng(0)

    def check(self, row, marks):
        """The tokens tell everything, in whatever order they are."""
        seen = tokens(row, marks, self.engine)
        mixed = Tokens(seen.player, self.rng.permutation(seen.things))
        self.assertEqual(rebuilt(mixed, self.engine), tidy(row))
        return seen

    def test_league_games_are_rebuilt_at_every_decision(self):
        kinds, count = set(), 0
        for seed in range(3):
            game = FastGame(self.engine, seed)
            turns = [Turn(self.mind) for _ in range(8)]
            while waiting := game.waiting:
                shop = game.shop(waiting[0])
                seen = self.check(shop.state(), shop.shown())
                kinds |= {KINDS[kind] for kind in seen.things[:, 0]}
                game.apply(waiting[0], turns[waiting[0]].choose(shop))
                count += 1
        self.assertGreater(count, 2000)
        self.assertLessEqual({"hero", "board", "hand", "shop", "treasure", "pick"}, kinds)

    def test_made_up_tables_are_rebuilt(self):
        rng = random.Random(4)
        cards = list(self.catalog.values())
        names = sorted(self.engine.names)
        for seed in range(200):
            shop = some_shop(self.stock, random.Random(seed))
            run = shop.run
            for name in vars(run):  # every number that is remembered
                if isinstance(getattr(run, name), int) and name != "one_level":
                    setattr(run, name, rng.randint(0, 40))
            run.one_level, shop.locked = rng.random() < 0.5, rng.random() < 0.5
            run.offer_bonus, run.puffs = (3, rng.randint(0, 9)), (rng.randint(0, 9), 1)
            run.free_spells = set(rng.sample(names, 2))
            run.finished_quests = set(rng.sample(names, 3))
            shop.spells = rng.sample(cards, rng.randint(0, 20))
            for item in shop.items.values():
                item.brawl, item.if_won = (rng.randint(0, 5), 2), (1, rng.randint(0, 5))
                item.before = rng.choice((None, rng.choice(cards)))
                item.new, item.counter = rng.random() < 0.5, rng.randint(0, 9)
            shop.show()
            self.check(state(shop, self.engine), shown(shop))

    def test_every_number_of_the_state_is_told(self):
        """Changing any of them changes the tokens."""
        game = FastGame(self.engine, 3)
        for _ in range(8):
            self.mind.play_round(game)
        shop = game.shop(next(iter(game.waiting)))
        row, marks = shop.state(), shop.shown()
        seen, told = self.check(row, marks), 0
        for at in range(len(row)):
            other = [*row]
            other[at] += 1
            try:
                new = tokens(other, marks, self.engine)
            except (ValueError, KeyError, IndexError, TypeError):
                continue  # it was the zone of a card, or the length of a list
            told += 1
            self.assertFalse(
                np.array_equal(new.player, seen.player)
                and np.array_equal(new.things, seen.things),
                f"number {at}",
            )
        self.assertGreaterEqual(told, len(row) - len(marks) - 8)

    @unittest.skipUnless(RECORDINGS, "no recordings")
    def test_recorded_games_are_rebuilt_at_every_action(self):
        count = 0
        for path in RECORDINGS[:3]:
            messages = [e.message for e in session.load(path).events if e.from_server]
            for turn in turns(messages):
                for before, _ in actions(turn):
                    if not before.player:
                        continue
                    shop = shop_from(before, self.stock)
                    self.check(state(shop, self.engine), shown(shop))
                    count += 1
        self.assertGreater(count, 100)

    def test_the_shown_stats_are_there_too(self):
        shop = some_shop(self.stock, random.Random(1))
        fast = FastShop(self.engine, numbers=state(shop, self.engine))
        seen = tokens(fast.state(), fast.shown(), self.engine)
        on_table = seen.things[seen.things[:, 0] < KINDS.index("cast")][1:]
        found = on_table[:, AT["shown attack"] : AT["triple"] + 1]
        self.assertEqual(found.tolist(), [list(marks) for marks in fast.shown()])
        with self.assertRaisesRegex(ValueError, "another state"):
            tokens(fast.state(), fast.shown()[1:], self.engine)

    def test_cards_differ_in_what_the_catalog_says(self):
        known = facts(self.engine)
        self.assertEqual(len(known.numbers), len(self.catalog) + 1)
        self.assertFalse(known.numbers[0].any())
        self.assertLessEqual(np.abs(known.numbers).max(), 1)
        plain = self.stock.plain["Humpty Dumpty"]
        gold = self.stock.goldens["Humpty Dumpty"]
        one, two = (self.engine.number(card) + 1 for card in (plain, gold))
        self.assertEqual(known.names[one], known.names[two])
        self.assertFalse(np.array_equal(known.numbers[one], known.numbers[two]))
        self.assertEqual(len(THING), len(AT))


if __name__ == "__main__":
    unittest.main()
