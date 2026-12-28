import random
import unittest
from collections import Counter

from brawlin import catalog
from brawlin.fast import LIBRARY, Engine
from brawlin.fast_game import FastGame
from brawlin.fast_shop import FastShop
from brawlin.protocol import Zone
from brawlin.themes import ROUNDS, THEMES, members, plan, themed
from brawlin.tokens import ITEM, cards_at
from tests.test_capture import CATALOG


class PlanTest(unittest.TestCase):
    def test_two_of_the_seats_get_something(self):
        found = Counter()
        for seed in range(400):
            gifts = plan(seed, [1, 4, 6])
            self.assertEqual(gifts, plan(seed, [1, 4, 6]))
            self.assertIn(gifts.round, ROUNDS)
            self.assertEqual(len(gifts.themes), 2)
            self.assertLessEqual(set(gifts.themes), {1, 4, 6})
            found.update(gifts.themes.values())
        self.assertEqual(set(found), set(THEMES))
        self.assertGreater(found["dwarves"], found["royals"])
        self.assertEqual(len(plan(1, [2]).themes), 1)


@unittest.skipUnless(CATALOG.exists() and LIBRARY.exists(), "no engine or card catalog")
class ThemedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine(catalog.load(CATALOG))
        cls.cards = list(cls.engine.catalog.values())
        cls.names = {}
        for number, card in enumerate(cls.cards):
            if card.type == "Character" and card.in_pool:
                cls.names.setdefault((card.name, card.golden), number)

    def shop(self, board, level=6, offers=()):
        """The state of a shop with these (name, upgraded, bonus) on the board."""
        state = FastGame(self.engine, 1).shop(0).state()
        state[1], state[3] = 8, level
        start, wide = cards_at(state)
        rows = []
        for zone, cards in ((Zone.CHARACTER, board), (Zone.SHOP, offers)):
            for slot, (name, golden, bonus) in enumerate(cards):
                number = self.names[name, golden]
                known = dict.fromkeys(ITEM, 0) | {
                    "slot": slot, "price": -1, "tribes": -1,
                    "attack": self.cards[number].attack + bonus,
                    "health": self.cards[number].health + bonus,
                }  # fmt: skip
                rows += [number, int(zone), *(known[name] for name in ITEM), -1]
        end = start + state[start - 1] * wide
        state[start - 1] = len(rows) // wide
        state[start:end] = rows
        return FastShop(self.engine, numbers=state).state()

    def cards_of(self, state, zone):
        start, wide = cards_at(state)
        rows = [state[start + n * wide :][:wide] for n in range(state[start - 1])]
        return [row for row in rows if row[1] == zone]

    BOARD = [
        ("Tiny", False, 3), ("Black Cat", True, 90), ("Medusa", False, 0),
        ("Blind Mouse", False, 2), ("Sporko", True, 1), ("Lonely Prince", False, 0),
        ("Mad Mim", False, 0),
    ]  # fmt: skip
    OFFERS = [("Black Cat", False, 0), ("Medusa", False, 0), ("Sporko", False, 0)]

    def test_every_card_of_the_themes_is_known(self):
        for name, theme in THEMES.items():
            about, others = members(self.engine, name)
            self.assertEqual({self.cards[n].name for n in about}, set(theme.about))
            known = {self.cards[n].name for n in others} | set(theme.about)
            self.assertLessEqual(set(theme.others), known)
            self.assertFalse(set(about) & set(others))
            if theme.most > 1:
                self.assertGreater(len(others), 3, name)

    def test_what_is_given_is_like_what_it_replaces(self):
        before, met = self.shop(self.BOARD, offers=self.OFFERS), set()
        for seed in range(300):
            name = list(THEMES)[seed % len(THEMES)]
            state = themed(before, self.engine, name, random.Random(seed))
            if state is None:
                continue
            self.assertEqual(len(state), len(before))
            same = FastShop(self.engine, numbers=state).state()
            self.assertEqual(same, state)  # the engine takes it as it is
            start, wide = cards_at(before)
            fits = {self.cards[n].name for part in members(self.engine, name) for n in part}
            fits |= {"Triply"} if name == "dwarves" else set()
            normal, changed = Counter(), 0
            for n in range(before[start - 1]):
                old, new = (s[start + n * wide :][:wide] for s in (before, state))
                was, now = self.cards[old[0]], self.cards[new[0]]
                self.assertEqual(new[1:3], old[1:3])
                normal[now.name] += new[1] == Zone.CHARACTER and not now.golden
                if new == old:
                    continue
                changed += old[1] == Zone.CHARACTER
                met.add((name, now.name, new[1]))
                self.assertIn(now.name, fits)
                self.assertLessEqual(now.golden, was.golden)
                bonus = min(old[3] - was.attack, 8)
                self.assertEqual(new[3:5], [now.attack + bonus, now.health + bonus])
            self.assertLessEqual(max(normal.values()), 2)
            self.assertLessEqual(changed, THEMES[name].most)
        self.assertIn(("dwarves", "Lordy", Zone.CHARACTER), met)
        self.assertIn(("dwarves", "Lordy", Zone.SHOP), met)
        self.assertIn(("scam", "The Great Pumpkin", Zone.CHARACTER), met)
        self.assertIn(("single", "Echowood", Zone.CHARACTER), met)

    def test_who_fits_already_stays(self):
        before = self.shop(self.BOARD)
        for seed in range(30):
            state = themed(before, self.engine, "dwarves", random.Random(seed))
            names = [self.cards[row[0]].name for row in self.cards_of(state, Zone.CHARACTER)]
            self.assertEqual(names[0], "Tiny")

    def test_nothing_above_the_level(self):
        for level in range(2, 7):
            before = self.shop(self.BOARD[:2] + self.BOARD[3:4], level, self.OFFERS[:1])
            start, wide = cards_at(before)
            for seed, name in enumerate(list(THEMES) * 4):
                state = themed(before, self.engine, name, random.Random(seed))
                for n in range(0 if state is None else state[start - 1]):
                    row = start + n * wide
                    if state[row] != before[row]:
                        self.assertLessEqual(self.cards[state[row]].level, level)
        self.assertIsNone(themed(before[:3] + [2] + before[4:], self.engine, "scam", random))


if __name__ == "__main__":
    unittest.main()
