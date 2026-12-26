import random
import unittest

from brawlin import catalog
from brawlin.fast import LIBRARY, Engine, Luck, SameLuck
from brawlin.fast_shop import FastShop, SameLuckShop, moves, shown, state
from brawlin.fight import Cards
from brawlin.protocol import Zone
from brawlin.shop import Stock
from tests.test_capture import CATALOG as CARDS

ROOM = {Zone.TREASURE: 3, Zone.CHARACTER: 7, Zone.HAND: 4}


@unittest.skipUnless(LIBRARY.exists() and CARDS.exists(), "no engine or no card catalog")
class FastShopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = catalog.load(CARDS)
        cls.stock, cls.cards = Stock(cls.catalog), Cards(cls.catalog)
        cls.engine = Engine(cls.catalog)

    def assert_same(self, slow, fast, why):
        self.assertEqual(state(slow, self.engine), fast.state(), why)
        self.assertEqual(shown(slow), fast.shown(), why)
        self.assertEqual(slow.rng.count, fast.choices, why)

    def play(self, slow, fast, rng, count, why):
        """Random moves in both engines."""
        for _ in range(count):
            found, rows = moves(slow)
            self.assertEqual(rows, fast.moves(), why)
            if not found:
                return
            kinds = sorted({move.kind for move in found} - {"end turn"})
            kind = rng.choice(kinds or ["end turn"])
            chosen = rng.choice([n for n, m in enumerate(found) if m.kind == kind])
            slow.apply(found[chosen])
            fast.apply(chosen)
            self.assert_same(slow, fast, (why, kind))

    def test_games_are_the_same(self):
        for seed in range(12):
            rng = random.Random(seed)
            heroes = rng.sample(self.stock.pool["Hero"], 2)
            slow = [SameLuckShop(self.stock, h, seed + n) for n, h in enumerate(heroes)]
            fast = [FastShop(self.engine, h, seed + n) for n, h in enumerate(heroes)]
            for round in range(1, 9):
                for one, other in zip(slow, fast):
                    one.next_round()
                    other.next_round()
                    self.assert_same(one, other, (seed, round))
                    self.play(one, other, rng, 12, (seed, round))
                sides = [shop.side() for shop in slow]
                result = SameLuck(self.cards, *sides, round).run()
                self.assertEqual(fast[0].brawl(fast[1], round), result)
                for n, shop in enumerate(slow):
                    won = None if result.winner is None else result.winner == n
                    shop.fought(sides[n], sides[1 - n], won, result.damage)
                    shop.show()
                    self.assert_same(shop, fast[n], (seed, round, "fought"))

    def test_made_up_tables_are_the_same(self):
        for seed in range(250):
            rng = random.Random(seed)
            slow = self.some_shop(rng)
            fast = FastShop(self.engine, seed=seed, numbers=state(slow, self.engine))
            slow.rng = Luck(seed)
            slow.next_round()
            fast.next_round()
            self.assert_same(slow, fast, seed)
            self.play(slow, fast, rng, 12, seed)

    def some_shop(self, rng):
        hero = rng.choice(self.stock.pool["Hero"])
        shop = SameLuckShop(self.stock, None)
        shop.hero, shop.level = hero, rng.randint(2, 6)
        shop.round, shop.health = rng.randint(1, 12), rng.randint(1, 40)
        shop.run.next_gold = rng.choice((0, 20))
        few = rng.sample(self.stock.pool["Character"], 3)
        for zone, slots in ROOM.items():
            for slot in rng.sample(range(slots), rng.randint(0, slots)):
                kind = "Treasure" if zone == Zone.TREASURE else "Character"
                if zone == Zone.HAND and rng.random() < 0.5:
                    kind = "Spell"
                known = self.stock.pool[kind]
                item = shop.add(rng.choice(few if kind == "Character" else known), zone, slot)
                if kind == "Spell":
                    item.price = 0
                item.counter = min(item.counter, rng.randint(1, 9))
        return shop

    def test_speed_run_plays(self):
        self.assertGreater(self.engine.library.shop_speed(self.engine.cards, 5, 1), 50)

    def test_a_failure_inside_does_not_end_python(self):
        shop = FastShop(self.engine)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            shop.apply(999)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            FastShop(self.engine, numbers=[1, 2, 3])
        with self.assertRaisesRegex(RuntimeError, "failed"):
            shop.brawl(shop)


if __name__ == "__main__":
    unittest.main()
