import random
import unittest
from collections import Counter
from unittest import mock

from brawlin import catalog
from brawlin.moves import Move, legal_moves
from brawlin.policy import ShopPolicy
from brawlin.protocol import Zone
from brawlin.royals import RoyalsPolicy
from brawlin.session import load
from brawlin.shop import Run, Shop, Stock
from brawlin.shop_replay import replay, replay_start, turns
from tests.test_capture import CATALOG as CARDS
from tests.test_capture import RECORDINGS
from tests.test_evaluate import params

AIMED = "Give a character +1/+1."


def pair(uuid, name, level, attack, health, text="", **more):
    """A character and its upgraded version."""
    both = level, attack, health, text
    twice = level, 2 * attack, 2 * health, text
    golden = params(uuid + 500, name, *twice, golden=True, **more)
    return params(uuid, name, *both, **more), golden


ALL = [
    *pair(1, "Pig", 2, 3, 3, tribes=["Animal"]),
    *pair(2, "Cat", 2, 1, 1),
    *pair(3, "Elf", 3, 3, 4),
    *pair(4, "Ogre", 4, 6, 6, tribes=["Monster"]),
    *pair(5, "Giant", 5, 9, 9),
    *pair(6, "Titan", 6, 12, 12),
    *pair(7, "Golden Chicken", 2, 2, 2, "I sell for 2 Gold."),
    params(40, "Sugar and Spice", 2, 0, 0, AIMED, "Spell"),
    params(41, "Mixawizzle", 3, 0, 0, "You can cast another spell this round.", "Spell"),
    params(42, "Turkish Delight", 2, 0, 0, "+1 XP.", "Spell"),
    *(
        params(50 + n, f"Trinket {n}", n // 4 + 2, 0, 0, "", "Treasure")
        for n in range(24)
    ),
    params(43, "Feed the Kraken", 4, 0, 0, "Devour a character.", "Spell"),
    params(91, "Wand of Weirding", 7, 0, 0, "Cast twice.", "Treasure"),
    params(90, "Fool's Gold", 7, 0, 0, "+4 Gold each round.", "Treasure"),
    params(95, "Nobody", 2, 0, 0, "", "Hero"),
    params(96, "Loki", 2, 0, 0, "", "Hero"),
    *(
        params(100 + n, name, 2, 0, 0, "", "Hero")
        for n, name in enumerate(("The Fates", "Mad Catter", "Apocalypse", "The Sphinx"))
    ),
    params(104, "Mask", 2, 0, 0, "", "Hero"),
    params(44, "Free Roll", 2, 0, 0, "Roll for free.", "Spell"),
    params(45, "It Was All a Dream", 2, 0, 0, "Choose a hero.", "Spell"),
    *(params(110 + n, f"Hydra {n}", 6, 8, 8) for n in range(7)),
]
CATALOG = {p.uuid: p for p in ALL}
CHARACTER, HAND, SHOP, TREASURE = (
    Zone.CHARACTER, Zone.HAND, Zone.SHOP, Zone.TREASURE,
)  # fmt: skip


class ShopTest(unittest.TestCase):
    def setUp(self):
        self.stock = Stock(CATALOG)
        self.shop = self.start()

    def start(self, hero="Nobody", seed=1, rounds=1):
        found = next(p for p in ALL if p.name == hero)
        shop = Shop(self.stock, found, random.Random(seed))
        for _ in range(rounds):
            shop.next_round()
        return shop

    def put(self, name, zone=CHARACTER, slot=0, golden=False, shop=None):
        shop = shop or self.shop
        known = next(p for p in ALL if p.name == name and p.golden == golden)
        old = shop.zone(zone).get(slot)
        if old:
            del shop.items[old.id]
        item = shop.add(known, zone, slot)
        shop.show()
        return item

    def do(self, kind, item=None, zone=None, slot=None, target=None):
        card = self.shop.state.cards.get(item.id) if item else None
        aim = self.shop.state.cards.get(target.id) if target else None
        self.shop.apply(Move(kind, (), card, zone, slot, aim))

    # Rounds

    def test_gold_grows_and_does_not_carry_over(self):
        shop, gold = self.start(), []
        for _ in range(13):
            gold.append(shop.gold)
            shop.next_round()
        self.assertEqual(gold, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 12])

    def test_three_xp_make_a_level_up_to_six(self):
        shop, seen = self.start(), []
        for _ in range(14):
            seen.append((shop.level, shop.xp))
            shop.next_round()
        self.assertEqual(seen[:4], [(2, 0), (2, 1), (2, 2), (3, 0)])
        self.assertEqual(seen[12:], [(6, 0), (6, 0)])

    def test_the_shop_grows_with_the_round(self):
        shop, seen = self.start(), {}
        for _ in range(8):
            kinds = Counter(i.params.type for i in shop.zone(SHOP).values())
            seen[shop.round] = kinds["Character"], kinds["Spell"]
            shop.next_round()
        self.assertEqual(seen[2], (3, 1))
        self.assertEqual(seen[3], (4, 1))
        self.assertEqual(seen[6], (4, 1))
        self.assertEqual(seen[7], (5, 1))

    def test_loki_gets_no_spells(self):
        self.assertNotIn(5, self.start("Loki").zone(SHOP))

    def test_treasures_that_give_gold(self):
        self.put("Fool's Gold", TREASURE)
        self.shop.next_round()
        self.assertEqual(self.shop.gold, 7)
        self.assertNotIn(5, self.shop.zone(SHOP))

    def test_only_offers_up_to_our_level(self):
        shop, seen = self.start(), Counter()
        shop.level = 5
        for _ in range(500):
            shop.stock_shop()
            seen.update(i.params.level for i in shop.zone(SHOP).values())
        self.assertEqual(set(seen), {2, 3, 4, 5})

    def test_a_locked_shop_keeps_its_cards_and_fills_the_gaps(self):
        self.do("buy", self.shop.zone(SHOP)[2], CHARACTER, 0)
        kept = {s: i.id for s, i in self.shop.zone(SHOP).items()}
        self.do("lock")
        self.shop.next_round()
        now = {s: i.id for s, i in self.shop.zone(SHOP).items()}
        self.assertEqual({s: now[s] for s in kept}, kept)
        self.assertIn(2, now)
        self.assertFalse(self.shop.locked)

    # Moves

    def test_buying_costs_gold_and_makes_room(self):
        there = self.put("Elf", CHARACTER, 3)
        cat = self.put("Cat", SHOP, 2)
        self.do("buy", cat, CHARACTER, 3)
        self.assertEqual(self.shop.gold, 0)
        self.assertEqual((cat.zone, cat.slot), (CHARACTER, 3))
        self.assertEqual((there.zone, there.slot), (HAND, 0))

    def test_moving_swaps(self):
        elf, cat = self.put("Elf", CHARACTER, 0), self.put("Cat", HAND, 1)
        self.do("play", cat, CHARACTER, 0)
        self.assertEqual((cat.spot, elf.spot), ((CHARACTER, 0), (HAND, 1)))

    def test_rolling(self):
        before = {i.id for i in self.shop.zone(SHOP).values()}
        self.do("roll")
        self.assertEqual(self.shop.gold, 1)
        self.assertFalse(before & {i.id for i in self.shop.zone(SHOP).values()})

    def test_selling(self):
        self.do("sell", self.put("Titan"))
        self.assertEqual(self.shop.gold, 3)
        self.do("sell", self.put("Golden Chicken"))
        self.assertEqual(self.shop.gold, 5)
        self.do("sell", self.put("Golden Chicken", golden=True))
        self.assertEqual(self.shop.gold, 9)

    def test_one_spell_a_round(self):
        cat = self.put("Cat")
        spell = self.put("Sugar and Spice", SHOP, 5)
        self.do("cast", spell, target=cat)
        self.assertEqual((cat.attack, cat.health), (2, 2))
        self.put("Sugar and Spice", SHOP, 5)
        self.shop.gold = 10
        self.shop.show()
        kinds = {m.kind for m in legal_moves(self.shop.state, CATALOG)}
        self.assertNotIn("cast", kinds)

    def test_spells_never_get_on_the_board(self):
        spell = next(p for p in ALL if p.type == "Spell")
        cat = next(p for p in ALL if p.name == "Cat" and not p.golden)
        held = [self.shop.receive(spell) for _ in range(5)]
        self.assertEqual([item and item.spot for item in held[3:]], [(HAND, 3), None])
        offer = self.put("Cat", SHOP, 0)
        self.shop.place(offer, HAND, 2)  # where a spell is
        self.assertEqual((offer.spot, held[2].spot), ((CHARACTER, 0), (HAND, 2)))
        self.assertEqual(self.shop.receive(cat).spot, (CHARACTER, 1))

    def test_a_spell_cast_twice_devours_only_once(self):
        self.shop.gold = 10
        cat = self.put("Cat")
        self.put("Wand of Weirding", TREASURE)
        self.do("cast", self.put("Feed the Kraken", SHOP, 5), target=cat)
        self.assertEqual(self.shop.gold, 10 - 4 + 2)
        self.assertNotIn(cat.id, self.shop.items)

    def test_a_spell_can_give_xp(self):
        self.shop.gold = 10
        self.do("cast", self.put("Turkish Delight", SHOP, 5))
        self.assertEqual(self.shop.xp, 1)

    def test_mixawizzle_lasts_for_one_fight(self):
        cat = self.put("Cat")
        cat.give(2, 2)
        self.shop.gold = 10
        self.do("cast", self.put("Mixawizzle", SHOP, 5), target=cat)
        self.assertEqual((cat.name, cat.attack, cat.health), ("Elf", 5, 6))
        self.shop.next_round()
        self.assertEqual((cat.name, cat.attack, cat.health), ("Cat", 3, 3))

    # Upgrades

    def triple(self, zone=CHARACTER, slot=4):
        self.put("Cat", CHARACTER, 0).give(2, 0)
        self.put("Cat", HAND, 0).give(0, 3)
        third = self.put("Cat", SHOP, 2)
        self.assertTrue(self.shop.state.cards[third.id].makes_triple)
        self.do("buy", third, zone, slot)
        return next(i for i in self.shop.ours() if i.golden)

    def test_three_make_an_upgraded_one_with_all_their_gains(self):
        golden = self.triple()
        self.assertEqual(len(self.shop.ours()), 1)
        self.assertEqual((golden.attack, golden.health), (4, 5))
        self.assertEqual(golden.spot, (CHARACTER, 4))

    def test_upgrading_works_with_no_room_left(self):
        for slot in range(1, 7):
            self.put("Pig" if slot % 2 else "Elf", CHARACTER, slot, golden=True)
        for slot in range(1, 4):
            self.put("Ogre", HAND, slot, golden=True)
        golden = self.triple(HAND, 3)
        self.assertIn(golden.spot, [(CHARACTER, 0), (HAND, 0)])
        self.assertEqual(self.shop.zone(HAND)[3].name, "Ogre")

    def test_an_upgrade_brings_a_choice_of_treasures(self):
        self.triple()
        choice = self.shop.state.choice
        found = [CATALOG[c.template] for c in choice.cards]
        self.assertEqual({p.level for p in found}, {2})
        self.assertEqual(len({p.name for p in found}), 3)
        kinds = {m.kind for m in legal_moves(self.shop.state, CATALOG)}
        self.assertEqual(kinds, {"pick", "skip"})
        self.shop.apply(Move("pick", (), choice.cards[1]))
        self.assertIsNone(self.shop.state.choice)
        held = self.shop.zone(TREASURE)
        self.assertEqual([i.name for i in held.values()], [found[1].name])

    def test_skipping_a_treasure_gives_gold(self):
        self.triple()
        gold = self.shop.gold
        self.do("skip")
        self.assertEqual(self.shop.gold, gold + 2)
        self.assertFalse(self.shop.zone(TREASURE))

    def test_a_fourth_treasure_replaces_one(self):
        old = [self.put(f"Trinket {n}", TREASURE, n - 20) for n in (20, 21, 22)]
        self.triple()
        choice = self.shop.state.choice
        self.assertEqual(len(choice.replaceable), 3)
        self.do_pick(choice.cards[0], old[1])
        self.assertNotIn(old[1].id, self.shop.items)
        self.assertEqual(len(self.shop.zone(TREASURE)), 3)

    # Heroes

    def offered(self):
        return [i.name for i in self.shop.zone(SHOP).values() if i.is_character]

    def test_the_fates_bring_the_first_character_until_it_is_upgraded(self):
        self.shop = self.start("The Fates")
        self.do("buy", self.put("Ogre", SHOP, 0), HAND, 0)  # far above our level
        self.shop.gold = 10
        self.do("buy", self.put("Cat", SHOP, 0), HAND, 1)
        for _ in range(3):
            self.shop.next_round()
            characters = [i for i in self.shop.zone(SHOP).values() if i.is_character]
            self.assertEqual(max(characters, key=lambda i: i.slot).name, "Ogre")
            self.assertEqual(self.offered().count("Ogre"), 1)
        self.shop.gold = 10
        self.do("roll")
        self.assertNotIn("Ogre", self.offered())  # only as a round starts
        self.shop.gold = 30
        for slot in (0, 1):
            self.do("buy", self.put("Ogre", SHOP, slot), HAND, slot + 2)
        self.assertTrue(any(i.golden for i in self.shop.ours()))
        self.do("skip")
        self.shop.next_round()
        self.assertNotIn("Ogre", self.offered())

    def test_the_fates_fill_the_last_gap_of_a_locked_shop(self):
        self.shop = self.start("The Fates")
        self.do("buy", self.put("Ogre", SHOP, 3), HAND, 0)  # from the middle
        self.do("lock")
        kept = {i.id for i in self.shop.zone(SHOP).values()}
        self.shop.next_round()
        shop = self.shop.zone(SHOP)
        self.assertLessEqual(kept, {i.id for i in shop.values()})
        new = [i for i in shop.values() if i.is_character and i.id not in kept]
        self.assertEqual(max(new, key=lambda i: i.slot).name, "Ogre")

    def test_mad_catter_gives_our_level_with_every_roll(self):
        self.shop = self.start("Mad Catter")
        self.shop.level, self.shop.gold = 3, 10

        def gained():
            offers = [i for i in self.shop.zone(SHOP).values() if i.is_character]
            return sorted(i.gained for i in offers)

        self.assertEqual(set(gained()), {(0, 0)})
        for do in (
            lambda: self.do("roll"),
            lambda: self.do("cast", self.put("Free Roll", SHOP, 5)),
        ):
            do()
            self.assertEqual(gained()[-2:], [(0, 0), (3, 3)])
        self.shop.next_round()
        self.assertEqual(set(gained()), {(0, 0)})

    def test_apocalypse_replaces_everyone_at_level_six(self):
        self.shop = self.start("Apocalypse")
        self.shop.level, self.shop.xp, self.shop.gold = 5, 2, 10
        self.put("Cat", CHARACTER, 3).give(50, 50)
        self.put("Pig", HAND, 0)
        self.put("Trinket 0", TREASURE, 0)
        self.do("cast", self.put("Turkish Delight", SHOP, 5))  # in the middle of a turn
        board = self.shop.zone(CHARACTER)
        self.assertEqual((self.shop.level, sorted(board)), (6, list(range(7))))
        self.assertEqual({i.params.level for i in board.values()}, {6})
        self.assertEqual(len({i.name for i in board.values()}), 7)
        self.assertFalse(any(i.golden for i in board.values()))
        self.assertFalse(self.shop.zone(HAND))
        self.assertEqual(len(self.shop.zone(TREASURE)), 1)

    def test_the_sphinx_repeats_spells_for_free(self):
        spell = "Turkish Delight"
        for hero, less in (("The Sphinx", True), ("Mask", False)):
            self.shop = self.start(hero)
            self.shop.gold = 10
            self.do("cast", self.put(spell, SHOP, 5))
            again = self.put(spell, SHOP, 5)
            self.assertEqual(self.shop.cost(again) == 0, less, hero)
        # Mask becomes it, and what was cast before counts too.
        sphinx = next(p for p in ALL if p.name == "The Sphinx")
        self.shop.receive(self.shop.stock.bare("It Was All a Dream"))
        dream = self.shop.zone(HAND)[0]
        with mock.patch.object(self.shop, "heroes_offered", lambda options: [sphinx] * 2):
            self.shop.next_round()
            self.do("cast", dream)
        self.shop.apply(Move("pick", (), self.shop.state.choice.cards[0]))
        self.assertTrue(self.shop.is_hero("The Sphinx"))
        self.assertEqual(self.shop.cost(self.put(spell, SHOP, 5)), 0)

    def do_pick(self, card, replaced):
        old = self.shop.state.cards[replaced.id]
        self.shop.apply(Move("pick", (), card, target=old))


@unittest.skipUnless(CARDS.exists(), "no card catalog available")
class WholeGameTest(unittest.TestCase):
    """With the real cards, whatever is played has to follow the rules."""

    @classmethod
    def setUpClass(cls):
        cls.catalog = catalog.load(CARDS)
        cls.stock = Stock(cls.catalog)
        cls.heroes = [p for p in cls.catalog.values() if p.type == "Hero" and p.level]

    def play(self, choose, seed):
        rng = random.Random(seed)
        shop = Shop(self.stock, rng.choice(self.heroes), rng)
        for _ in range(12):
            shop.next_round()
            for _ in range(400):
                if shop.done:
                    break
                shop.apply(choose(shop.state, legal_moves(shop.state, self.catalog)))
                spots = [i.spot for i in shop.items.values()]
                self.assertEqual(len(set(spots)), len(spots))
                self.assertGreaterEqual(shop.gold, 0)
                self.assertTrue(all(s < 7 for s in shop.zone(CHARACTER)))
                self.assertTrue(all(s < 4 for s in shop.zone(HAND)))
            self.assertTrue(shop.done, "an endless round")
        return shop

    def test_by_chance(self):
        for seed in range(12):
            rng = random.Random(seed)
            self.play(lambda state, moves, rng=rng: rng.choice(moves), seed)

    def test_an_upgrade_cast_twice_upgrades_once(self):
        shop = Shop(self.stock, None, random.Random(1))
        shop.next_round()
        for item in list(shop.items.values()):
            del shop.items[item.id]
        name = "Wand of Weirding"
        shop.add(self.stock.bare(name), TREASURE, 0)
        spell = shop.add(self.stock.bare("Knighthood"), SHOP, 5)
        target = shop.add(self.stock.bare("Kitty Cutpurse"), CHARACTER, 0)
        shop.gold = 20
        shop.cast(spell, target)
        self.assertTrue(target.golden)
        golden = target.params
        self.assertEqual((target.attack, target.health), (golden.attack, golden.health))

    def test_the_bots_can_play_here(self):
        for policy in (ShopPolicy, RoyalsPolicy):
            for seed in range(3):
                with self.subTest(policy.__name__, seed=seed):
                    bot = policy(self.catalog, random.Random(seed))
                    shop = self.play(bot.choose, seed)
                    self.assertGreaterEqual(len(shop.zone(CHARACTER)), 6)


@unittest.skipUnless(RECORDINGS and CARDS.exists(), "no recordings available")
class RecordedShopsTest(unittest.TestCase):
    """With chance as it was, the shop has to show what the server showed."""

    def test_plays_recorded_turns_again(self):
        stock = Stock(catalog.load(CARDS))
        same, total, starts = Counter(), Counter(), []
        for path in RECORDINGS[::6]:
            messages = [e.message for e in load(path).events if e.from_server]
            run, last = Run(), None
            for turn in turns(messages):
                for step in replay(turn, stock, run):
                    total[step.kind] += 1
                    same[step.kind] += not step.problems
                if last and turn[0]["round"] == last[0]["round"] + 1:
                    try:
                        starts.append(replay_start(last, turn, stock))
                    except StopIteration:  # a turn where nothing was done
                        pass
                last = turn
        if total.total() < 500:
            self.skipTest("too few turns to judge")
        self.assertGreater(same.total() / total.total(), 0.95)
        for kind in ("buy", "move", "sell", "lock"):
            self.assertGreater(same[kind] / total[kind], 0.95, kind)
        # Fights can bring gold too, but nothing else.
        wrong = [p for found in starts for p in found if not p.startswith("gold")]
        self.assertLess(len(wrong) / len(starts), 0.1)


if __name__ == "__main__":
    unittest.main()
