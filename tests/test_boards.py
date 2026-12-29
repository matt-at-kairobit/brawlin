import unittest

from brawlin.fast import LIBRARY
from tests.test_capture import CATALOG as CARDS

try:
    import numpy  # noqa: F401

    from brawlin import boards, self_play
    from brawlin.boards import Board, Unit
    from brawlin.self_play import FastGame
except ImportError:
    numpy = None

READY = LIBRARY.exists() and CARDS.exists()


@unittest.skipIf(numpy is None, "no numpy")
class ReportTest(unittest.TestCase):
    def test_what_boards_have_in_common(self):
        cat = Unit(1, "Cat", True, 9, 4, ("Animal", "Good"))
        dog = Unit(5, "Dog", False, 2, 3, ("Animal", "Evil"))
        king = Unit(2, "King", False, 1, 1, ("Good", "Royal"))
        found = [
            Board(1, "player", "Merlin", 12, 6, 20, (cat, dog), ("Wand",)),
            Board(2, "player", "Loki", 14, 5, 3, (cat, king), ()),
            Board(3, "trained", "Loki", 9, 4, 8, (), ()),
        ]
        lines = list(boards.report(found, show=1))
        self.assertEqual(lines[0], "player: 2 of 3 games won")
        self.assertIn("round 13, level 5.5, 2.0 characters, 1.0 of them", lines[1])
        self.assertIn("attack 10.5 and health 6 in all", lines[1])
        self.assertEqual(lines[2], "  characters: Cat 100%, Dog 50%, King 50%")
        self.assertEqual(lines[3], "  treasures: Wand 50%")
        self.assertEqual(lines[4], "  largest tribe: 2 Animal 50%, 1 Animal 50%")
        self.assertEqual(lines[6:10], [
            "  Merlin, round 12, level 6, 20 health (game 1)",
            "    front: Cat* 9/4", "    back: Dog 2/3", "    treasures: Wand",
        ])  # fmt: skip
        self.assertNotIn("(game 2)", "\n".join(lines))
        self.assertIn("  largest tribe: none 100%", lines)


@unittest.skipIf(numpy is None, "no numpy")
@unittest.skipUnless(READY, "no engine or no card catalog")
class WinnersTest(unittest.TestCase):
    def test_it_is_the_table_of_the_winner(self):
        self_play.prepare(CARDS, {}, "cpu")
        (board,), failed = boards.play([5], "trained", "trained")
        game = FastGame(self_play._mind.engine, 5)
        self_play._mind.finish(game)
        shop = game.shop(game.standing[0])
        state = shop.state()
        self.assertEqual(failed, 0)
        self.assertEqual(board.round, game.table().round)
        self.assertEqual((board.level, board.health), (state[3], state[5]))
        cards = list(self_play._mind.engine.catalog.values())
        self.assertEqual(board.hero, cards[state[0]].name)
        self.assertTrue(1 <= len(board.units) <= 7 and len(board.treasures) <= 3)
        slots = [unit.slot for unit in board.units]
        self.assertEqual(slots, sorted(set(slots)))
        self.assertTrue(set(slots) <= set(range(1, 8)))

    def test_the_boards_of_a_hero(self):
        self_play.prepare(CARDS, {}, "cpu")
        found, failed = boards.play(range(4), "trained", "trained", "Peter Pants")
        self.assertEqual((len(found), failed), (4, 0))
        self.assertEqual({board.hero for board in found}, {"Peter Pants"})
        self.assertLessEqual(max(board.level for board in found), 3)
        self.assertGreater(len({board.place for board in found}), 1)
        lines = list(boards.of_hero(found, show=2))
        self.assertTrue(lines[0].startswith("Peter Pants: place "))
        best = min(board.place for board in found)
        self.assertIn(f"  place {best}:", lines)
        self.assertEqual(sum("(game " in line for line in lines), 2)
        with self.assertRaisesRegex(ValueError, "no such hero: Peter Pan"):
            boards.play([0], "trained", "trained", "Peter Pan")

    def test_games_in_other_processes(self):
        found, failed = boards.winners("critic", 3, CARDS, {}, "trained", workers=2)
        self.assertEqual(([board.seed for board in found], failed), ([0, 1, 2], 0))
        self.assertTrue({board.side for board in found} <= {"critic", "trained"})
        with self.assertRaisesRegex(ValueError, "the players are"):
            boards.winners("somebody", 1, CARDS, {})
        with self.assertRaisesRegex(FileNotFoundError, "no.pt"):
            boards.winners("player", 1, CARDS, {"player": "no.pt"})


if __name__ == "__main__":
    unittest.main()
