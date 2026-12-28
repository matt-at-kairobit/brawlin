import random
import unittest
from unittest import mock

from brawlin import catalog
from brawlin.fast import LIBRARY, Engine, Luck, NotBuilt, SameLuck, ended, table
from brawlin.fight import Cards, Fighter, Side
from brawlin.replay import Replay, _Different, recorded, replay_game
from brawlin.session import load
from tests.test_capture import CATALOG as CARDS
from tests.test_capture import RECORDINGS
from tests.test_fight import CATALOG, fighter, side


class Logged(Replay):
    """Writes down which option chance took in the recording."""

    def __init__(self, *args):
        self.script = []
        super().__init__(*args)

    def pick(self, why, source, options):
        found = super().pick(why, source, options)
        self.script.append(list(options).index(found))
        return found


class LuckTest(unittest.TestCase):
    def test_is_the_known_generator(self):
        luck = Luck(1234567)  # the first numbers of SplitMix64 for this seed
        found = [luck.pick(1 << 64) for _ in range(3)]
        self.assertEqual(
            found, [6457827717110365317, 3203168211198807973, 9817491932198370423]
        )

    def test_is_fair(self):
        luck = Luck(1)
        found = [luck.pick(3) for _ in range(3000)]
        self.assertTrue(all(900 < found.count(n) < 1100 for n in range(3)))


class NotBuiltTest(unittest.TestCase):
    def test_says_how_to_build_it(self):
        with self.assertRaisesRegex(NotBuilt, "cargo build"):
            Engine(CATALOG, "nowhere.dll")


@unittest.skipUnless(LIBRARY.exists(), "the compiled engine is not built")
class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine, cls.cards = Engine(CATALOG), Cards(CATALOG)

    def both(self, make, seed):
        """The same fight in both engines."""
        fast = self.engine.fight(*make(), seed)
        fight = SameLuck(self.cards, *make(), seed)
        result = fight.run()
        return fast, ended(fight, result, fight.luck.count)

    def test_small_fights_are_the_same(self):
        def make():
            ours = side(
                fighter("Romeo", 0), fighter("Black Cat", 1, golden=True),
                fighter("Vain-Pire", 2), fighter("Baba Yaga", 5),
                treasures=["Mirror Mirror", "Mimic"], spells=["Earthquake"],
            )  # fmt: skip
            theirs = side(
                fighter("Medusa", 0), fighter("Southern Siren", 1), fighter("King", 3),
                fighter("Court Wizard", 5), fighter("Juliet", 6), treasures=["Orb"],
            )  # fmt: skip
            return ours, theirs

        for seed in range(200):
            fast, slow = self.both(make, seed)
            self.assertEqual(fast, slow, seed)

    def test_leaves_the_sides_alone(self):
        ours, theirs = side(fighter("Soldier", 0)), side(fighter("Archer", 4))
        first = self.engine.fight(ours, theirs, 5)
        self.assertEqual(self.engine.fight(ours, theirs, 5), first)
        self.assertEqual((ours.fighters[0].health, len(ours.board)), (3, 1))

    def test_odds_count_every_fight(self):
        ours = side(fighter("Soldier", 0), fighter("Soldier", 1))
        odds = self.engine.odds(ours, side(fighter("Soldier", 0)), 1000, 1)
        self.assertEqual((odds.wins, odds.draws, odds.damage), ((1000, 0), 0, (0, 3000)))
        even = side(fighter("Archer", 0)), side(fighter("Archer", 0))
        odds = self.engine.odds(*even, 1000, 1)
        self.assertEqual(sum(odds.wins) + odds.draws, 1000)
        self.assertGreater(min(odds.wins), 400)

    def test_a_script_that_does_not_fit_is_refused(self):
        sides = side(fighter("Soldier", 0)), side(fighter("Soldier", 0))
        self.assertEqual(self.engine.fight(*sides, script=[1, 0]).choices, 2)
        for script in ([], [0], [2, 0], [0, -1]):
            with self.subTest(script), self.assertRaisesRegex(RuntimeError, "script"):
                self.engine.fight(*sides, script=script)

    def test_a_failure_inside_does_not_end_python(self):
        broken = side(fighter("Soldier", 0))
        broken.fighters[0].slot = 9
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.engine.fight(broken, side(fighter("Soldier", 0)))

    def test_a_catalog_it_cannot_read(self):
        self.assertEqual(len(table(CATALOG.values()).splitlines()), len(CATALOG))


@unittest.skipUnless(LIBRARY.exists() and CARDS.exists(), "no engine or no card catalog")
class RealCardsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = catalog.load(CARDS)
        cls.engine, cls.cards = Engine(cls.catalog), Cards(cls.catalog)
        cls.kinds = {
            kind: [p for p in cls.catalog.values() if p.type == kind]
            for kind in ("Character", "Treasure", "Spell", "Hero")
        }
        # An upgraded Papa Bear cannot come up: no Mama Bear fits it, in either engine.
        cls.kinds["Character"] = [
            p for p in cls.kinds["Character"] if not (p.name == "Papa Bear" and p.golden)
        ]

    def some_side(self, rng) -> Side:
        fighters = []
        for slot in rng.sample(range(7), rng.choice((2, 5, 7, 7))):
            known = rng.choice(self.kinds["Character"])
            stats = known.attack + rng.randint(0, 15), known.health + rng.randint(1, 15)
            tribes, quest = frozenset(known.subtypes), rng.choice((0, 1, 20))
            fighters.append(Fighter(known, *stats, slot, tribes, quest=quest))
        treasures = rng.choices(self.kinds["Treasure"], k=rng.randint(0, 3))
        spells = rng.choices(self.kinds["Spell"], k=rng.randint(0, 2))
        hero = rng.choice(self.kinds["Hero"])
        monsters = rng.choice((0, 0, 7))
        level = rng.randint(2, 6)
        royals = rng.choice((0, 3))
        hand = [fighters.pop()] if hero.name == "Mordred" and len(fighters) > 2 else []
        return Side(
            fighters, level, treasures, spells, hero, hand, monsters=monsters,
            royals=royals,
        )  # fmt: skip

    def test_made_up_fights_are_the_same(self):
        for seed in range(1500):
            rng = random.Random(seed)
            ours, theirs = self.some_side(rng), self.some_side(rng)
            fast = self.engine.fight(ours, theirs, seed)
            fight = SameLuck(self.cards, ours, theirs, seed)
            result = fight.run()
            self.assertEqual(fast, ended(fight, result, fight.luck.count), seed)

    def test_cards_that_feed_on_each_other_do_the_same(self):
        names = {"Echowood", "Cupid", "Soltak Ancient", "Ashwood Elm", "Burn Beard"}
        names |= {"Good Boy", "Triply", "Angry", "Medusa", "Shoulder Faeries"}
        some = [p for p in self.kinds["Character"] if p.name in names]
        table = [p for p in self.kinds["Treasure"] if p.name == "The Round Table"]
        kinds = {"Character": some, "Treasure": self.kinds["Treasure"] + 30 * table}
        with mock.patch.object(type(self), "kinds", self.kinds | kinds):
            for seed in range(1500):
                rng = random.Random(seed)
                ours, theirs = self.some_side(rng), self.some_side(rng)
                fast = self.engine.fight(ours, theirs, seed)
                fight = SameLuck(self.cards, ours, theirs, seed)
                result = fight.run()
                self.assertEqual(fast, ended(fight, result, fight.luck.count), seed)

    @unittest.skipUnless(RECORDINGS, "no recordings available")
    def test_recorded_fights_are_the_same(self):
        same = 0
        for path in RECORDINGS[::6]:
            messages = (e.message for e in load(path).events if e.from_server)
            for fight, _ in replay_game(recorded(messages), self.catalog, self.cards):
                again = Logged(fight, self.catalog, self.cards, False)
                try:
                    result = again.run()
                    again.finish()
                except _Different:
                    continue  # the Python engine does not repeat it either
                sides = fight.side(0, self.catalog), fight.side(1, self.catalog)
                fast = self.engine.fight(*sides, script=again.script)
                self.assertEqual(fast, ended(again, result, len(again.script)))
                same += 1
        self.assertGreater(same, 100)


if __name__ == "__main__":
    unittest.main()
