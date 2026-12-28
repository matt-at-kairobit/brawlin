import unittest

import numpy as np

from brawlin import catalog
from brawlin.fast import LIBRARY, Engine, SameLuck
from brawlin.fast_shop import FastShop, SameLuckShop, state
from brawlin.fight import Cards
from brawlin.protocol import Zone
from brawlin.shop import Stock
from tests.test_capture import CATALOG

if LIBRARY.exists():
    from brawlin import placing
    from brawlin.placing import plain, search, seen, standing, swaps, units, worth


@unittest.skipUnless(LIBRARY.exists() and CATALOG.exists(), "the engine is not built")
class PlacingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine(catalog.load(CATALOG))
        cls.stock = Stock(cls.engine.catalog)
        cards = cls.engine.catalog.values()
        cls.known = {(p.name, p.type): p for p in cards if not p.golden}

    def table(self, *names, treasures=(), hero=None) -> SameLuckShop:
        shop = SameLuckShop(self.stock, self.known[hero, "Hero"] if hero else None, 1)
        for slot, name in enumerate(treasures):
            shop.add(self.known[name, "Treasure"], Zone.TREASURE, slot)
        for slot, name in enumerate(names):
            if name:
                shop.add(self.known[name, "Character"], Zone.CHARACTER, slot)
        return shop

    def board(self, *names, **more) -> FastShop:
        return FastShop(self.engine, numbers=state(self.table(*names, **more), self.engine))

    def test_shoulder_faeries_fight_as_they_are_shown(self):
        shop = self.table("Shoulder Faeries", "Lancelot", "Medusa")
        faeries = shop.side().fighters[0]
        self.assertEqual((faeries.attack, faeries.health, faeries.full), (3, 9, 9))
        # The compiled shop has to send them the same way.
        cards, names = Cards(self.engine.catalog), ("Shoulder Faeries", "Lancelot")
        for seed in range(30):
            ours, theirs = self.table(*names), self.table("King Arthur", "Lancelot")
            slow = SameLuck(cards, ours.side(), theirs.side(), seed).run()
            fast = self.board(*names).brawl(self.board("King Arthur", "Lancelot"), seed)
            self.assertEqual(fast, slow)

    def test_the_place_of_a_magic_sword_matters(self):
        ours = self.board("Good Boy", "Baba Yaga", treasures=["Magic Sword +100"])
        layouts = np.array([[0, 1, *5 * [-1]], [1, 0, *5 * [-1]]])
        rivals = [self.board("King Arthur", "Lancelot", "Medusa", "Good Boy")]
        points = worth(ours, rivals, layouts, 1, 200)
        self.assertNotEqual(*points)
        np.testing.assert_array_equal(points, worth(ours, rivals, layouts, 1, 200))

    def test_everyone_has_to_stand_somewhere(self):
        ours = self.board("Lancelot", "Medusa")
        with self.assertRaises(RuntimeError):
            worth(ours, [ours], [[0, *6 * [-1]]], 1, 1)

    def test_swaps(self):
        found = swaps(np.array([0, 1, -1, -1, -1, -1, -1]))
        self.assertEqual(len(found), 11)  # 21 pairs, 10 of them of empty slots
        self.assertEqual(len(np.unique(found, axis=0)), 11)

    def test_what_is_seen_does_not_tell_how_they_stand(self):
        names = ["Good Boy", "Baba Yaga", "Lancelot"]
        one = self.board(*names, hero="Merlin", treasures=["Sting"])
        other = self.board(None, *names[::-1], hero="Merlin", treasures=["Sting"])
        (first, now), (second, then) = plain(one), plain(other)
        for a, b in zip(seen(first), seen(second), strict=True):
            # The order of the rows means nothing to the network.
            self.assertEqual(_rows(a), _rows(b))
        self.assertNotEqual(now.tolist(), then.tolist())
        # The numbers of a layout mean the rows of `seen`.
        cards = seen(first)[1][:, 1]
        self.assertEqual(
            [cards[who] for who in now if who >= 0],
            [units(one)[who][1] for who in standing(units(one)) if who >= 0],
        )

    def test_search_finds_the_better_place(self):
        # Baba Yaga helps those in front of her, and only from the back row.
        ours = self.board("Baba Yaga", "Lancelot", "Lancelot")
        rivals = [self.board("Medusa", "Lancelot", "King Arthur")]
        found = search(ours, rivals, 1)
        self.assertGreater(found.gain, 0)
        self.assertEqual(sorted(found.best), sorted(found.now))

    def test_lessons(self):
        placing.prepare(CATALOG)
        found, failed = placing.lessons([1], fights=5)
        self.assertEqual(failed, 0)
        self.assertGreater(len(found), 50)
        self.assertEqual(found.layouts.shape[1:], (placing.TRIES, placing.SLOTS))
        self.assertLessEqual(np.abs(found.worth).max(), 1)


def _rows(numbers: np.ndarray) -> list:
    return sorted(numbers.tolist()) if numbers.ndim > 1 else numbers.tolist()


if __name__ == "__main__":
    unittest.main()
