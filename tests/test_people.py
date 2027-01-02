import random
import unittest

from brawlin import catalog, session
from brawlin.fast import LIBRARY, Engine
from brawlin.fight import Fighter, Side
from tests.test_capture import CATALOG as CARDS
from tests.test_capture import RECORDINGS

try:
    import numpy as np

    from brawlin import people, self_play
    from brawlin.fast_shop import FastShop, SameLuckShop, moves
    from brawlin.game import playable
    from brawlin.people import Faced
    from brawlin.shop import Stock
except ImportError:
    people = None

READY = LIBRARY.exists() and CARDS.exists()


@unittest.skipIf(people is None, "no numpy")
@unittest.skipUnless(READY, "no engine or no card catalog")
class BoardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = catalog.load(CARDS)
        cls.engine, cls.stock = Engine(cls.catalog), Stock(cls.catalog)

    def plain(self, name, kind="Character"):
        return next(
            p for p in self.catalog.values()
            if (p.name, p.type, p.golden) == (name, kind, False)
        )  # fmt: skip

    def board(self, name, attack, health, treasures=()):
        params = self.plain(name)
        fighter = Fighter(params, attack, health, 0, frozenset(params.subtypes))
        return Side([fighter], 3, [self.plain(one, "Treasure") for one in treasures])

    def test_a_compiled_shop_gives_the_side_of_the_python_one(self):
        heroes, seen = playable(self.stock), 0
        for seed in range(12):
            rng = random.Random(seed)
            hero = rng.choice(heroes)
            fast = FastShop(self.engine, hero, seed, hero.health)
            slow = SameLuckShop(self.stock, hero, seed, health=hero.health)
            for _ in range(10):
                fast.next_round()
                slow.next_round()
                for _ in range(40):
                    found, rows = moves(slow)
                    if slow.done:
                        break
                    move = rng.randrange(len(rows))
                    fast.apply(move)
                    slow.apply(found[move])
                one, other = people.side_of(fast), slow.side()
                self.assertEqual(self.engine.written(one), self.engine.written(other))
                seen += len(one.fighters)
        self.assertGreater(seen, 100)

    def test_an_eye_of_ares_counts_for_who_is_there(self):
        side = self.board("Burn Beard", 7, 20)
        more = people._eyes(side, 2)
        self.assertEqual((more.fighters[0].attack, more.fighters[0].health), (17, 30))
        back = people._eyes(more, -2)
        self.assertEqual((back.fighters[0].attack, back.fighters[0].health), (7, 20))
        self.assertEqual(side.fighters[0].attack, 7)
        self.assertIs(people._eyes(side, 0), side)

    def test_the_stronger_board_wins(self):
        strong, weak = self.board("Lonely Prince", 9, 9), self.board("Lonely Prince", 1, 1)
        found = people.against(self.engine, strong, weak, 10, random.Random(1))
        self.assertEqual(found, [10, 10, 0, 40, 0])
        found = people.against(self.engine, weak, strong, 10, random.Random(1))
        self.assertEqual(found, [10, 0, 0, 0, 40])

    def test_games_against_boards_of_their_round(self):
        weak = self.board("Lonely Prince", 1, 1)
        strong = self.board("Lonely Prince", 5000, 5000)
        found = [
            Faced(0, 9, False, weak), Faced(0, 9, True, strong), Faced(1, 99, False, weak),
        ]  # fmt: skip
        table, failed = people.measure(found, "trained", 2, CARDS, {}, workers=1)
        self.assertEqual(failed, 0)
        self.assertTrue(table[0, 0] == table[1, 0] > 0 == table[2, 0])
        share = people.won(table)
        self.assertGreater(share[0], 0.9)
        self.assertLess(share[1], 0.1)
        lines = list(people.report(found, table, show=5))
        self.assertIn("against opponents:", lines)
        self.assertTrue(any(line.startswith("ours, beaten ") for line in lines))
        self.assertFalse(any("99" in line.split(":")[0] for line in lines))
        with self.assertRaisesRegex(ValueError, "no boards"):
            people.measure([], "trained", 2, CARDS, {})
        with self.assertRaisesRegex(ValueError, "the players are"):
            people.measure(found, "nobody", 2, CARDS, {})

    def test_the_margin_grows_with_fewer_games(self):
        values = np.tile([0.0, 1.0], 20)
        low, high = people._margin(values, np.arange(40))
        wide = people._margin(values, np.tile([0, 1], 20))
        self.assertTrue(0.2 < low < 0.5 < high < 0.8)
        self.assertEqual(wide, (0.0, 1.0))

    @unittest.skipUnless(RECORDINGS, "no recordings")
    def test_only_games_against_people_count(self):
        found, games = people.from_files(RECORDINGS, self.catalog)
        self.assertGreater(games, 0)
        self.assertEqual({one.game for one in found}, set(range(games)))
        self.assertTrue(all(one.side.fighters or one.round < 4 for one in found))
        self.assertGreater(sum(not one.ours for one in found), games)
        for path in RECORDINGS:
            sent = [e.message for e in session.load(path).events if e.from_server]
            if len(people.bots(sent)) > 1:
                self.assertEqual(people.from_files([path], self.catalog), ([], 0))
                break


if __name__ == "__main__":
    unittest.main()
