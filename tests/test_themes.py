import random
import unittest
from collections import Counter

from brawlin import catalog
from brawlin.fast import LIBRARY, Engine
from brawlin.fast_game import FastGame
from brawlin.fast_shop import FastShop
from brawlin.protocol import Zone
from brawlin.themes import (
    EARLY,
    ROUNDS,
    THEMES,
    WITHIN_REACH,
    _add,
    members,
    plan,
    themed,
    treasures,
)
from brawlin.tokens import ITEM, cards_at
from tests.test_capture import CATALOG


class PlanTest(unittest.TestCase):
    def test_who_gets_what(self):
        parts, wholes, builds = Counter(), Counter(), Counter()
        for seed in range(600):
            gifts = plan(seed, [1, 4, 6, 7])
            self.assertEqual(gifts, plan(seed, [1, 4, 6, 7]))
            self.assertEqual((len(gifts.gifts), len(gifts.builds)), (2, 1))
            self.assertFalse(set(gifts.gifts) & set(gifts.builds))
            self.assertLessEqual({*gifts.gifts, *gifts.builds}, set(gifts.seats))
            (part, whole) = sorted(gifts.gifts.values(), key=lambda gift: gift.whole)
            self.assertEqual((part.whole, whole.whole, whole.level), (False, True, 6))
            early = part.name == "spells"
            self.assertIn(part.round, EARLY if early else ROUNDS)
            self.assertEqual(part.level, 3 if early else 1)
            parts[part.name] += 1
            wholes[whole.name] += 1
            builds.update(gifts.builds.values())
        self.assertEqual(set(parts), set(THEMES))
        self.assertEqual(set(wholes), set(THEMES) - {"single"})
        self.assertEqual(set(builds), set(WITHIN_REACH))
        self.assertGreater(wholes["dwarves"], wholes["royals"])
        few = [plan(seed, [2]) for seed in range(60)]
        self.assertEqual({len(g.gifts) + len(g.builds) for g in few}, {1})
        self.assertEqual({len(g.gifts) for g in few}, {0, 1})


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
            given = treasures(self.engine, name)
            self.assertEqual({self.cards[n].name for n in given}, set(theme.treasures))
            if theme.most > 1:
                self.assertGreater(len(others), 3, name)

    def test_what_is_given_is_like_what_it_replaces(self):
        before, met = self.shop(self.BOARD, offers=self.OFFERS), set()
        for seed in range(600):
            name = list(THEMES)[seed % len(THEMES)]
            state = themed(before, self.engine, name, random.Random(seed))
            if state is None:
                continue
            if name != "spells":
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

    def test_a_whole_board(self):
        for board in (self.BOARD, self.BOARD[:4], [("Lordy", False, 0)] * 2, []):
            before = self.shop(board, offers=self.OFFERS)
            for seed in range(100):
                name = [name for name, theme in THEMES.items() if theme.most > 1][seed % 10]
                state = themed(before, self.engine, name, random.Random(seed), whole=True)
                self.assertEqual(FastShop(self.engine, numbers=state).state(), state)
                rows = self.cards_of(state, Zone.CHARACTER)
                self.assertEqual(sorted(row[2] for row in rows), list(range(7)))
                names = [self.cards[row[0]].name for row in rows]
                self.assertLessEqual(set(THEMES[name].about), set(names))
                fits = {
                    self.cards[n].name
                    for part in members(self.engine, name) for n in part
                }  # fmt: skip
                self.assertLessEqual(set(names), fits | {"Triply"})
                plain = Counter(row[0] for row in rows if not self.cards[row[0]].golden)
                self.assertLessEqual(max(plain.values()), 2)
                held = [self.cards[r[0]].name for r in self.cards_of(state, Zone.TREASURE)]
                self.assertEqual(sorted(held), sorted(THEMES[name].treasures))
                offers = [self.cards_of(s, Zone.SHOP) for s in (before, state)]
                self.assertEqual(*offers)

    def test_what_it_is_about_replaces_even_who_fits(self):
        dwarves = ["Tiny", "Angry", "Greedy", "Fanny", "Bossy", "Lucky", "Dubly"]
        before = self.shop([(name, False, 9) for name in dwarves])
        state = themed(before, self.engine, "dwarves", random.Random(1), whole=True)
        names = [self.cards[r[0]].name for r in self.cards_of(state, Zone.CHARACTER)]
        self.assertIn("Lordy", names)
        self.assertEqual(len(set(names) & set(dwarves)), 6)

    def test_spells_come_with_treasures(self):
        before = self.shop(self.BOARD[:5], 3)
        found, wanted = Counter(), {"Merlin's Hat", "Crystal Ball"}
        for seed in range(60):
            state = themed(before, self.engine, "spells", random.Random(seed))
            held = [self.cards[r[0]].name for r in self.cards_of(state, Zone.TREASURE)]
            self.assertLessEqual(set(held), wanted)
            found[len(held)] += 1
            # There are never more than three, and what is there already stays.
            for name in ("Fairy Tail", "Treasure Map", "Secret Stash")[: 3 - len(held)]:
                number = next(n for n, c in enumerate(self.cards) if c.name == name)
                free = set(range(3)) - {r[2] for r in self.cards_of(state, Zone.TREASURE)}
                _add(state, number, Zone.TREASURE, min(free))
            again = themed(state, self.engine, "spells", random.Random(0), whole=True)
            held = [self.cards[r[0]].name for r in self.cards_of(again, Zone.TREASURE)]
            self.assertEqual(len(held), 3)
            self.assertLessEqual(wanted, set(held))
        self.assertEqual(set(found), {1, 2})
        self.assertGreater(found[2], found[1])
        # Below level 3 there are none.
        state = themed(self.shop(self.BOARD[:5], 2), self.engine, "spells", random.Random(1))
        self.assertFalse(self.cards_of(state, Zone.TREASURE))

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
                    old = before[row] if n < before[start - 1] else None
                    if state[row] != old:
                        self.assertLessEqual(self.cards[state[row]].level, level)
        self.assertIsNone(themed(before[:3] + [2] + before[4:], self.engine, "scam", random))


if __name__ == "__main__":
    unittest.main()
