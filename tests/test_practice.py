import tempfile
import unittest
from pathlib import Path

from brawlin import catalog
from brawlin.fast import LIBRARY
from tests.test_capture import CATALOG as CARDS
from tests.test_capture import RECORDINGS

try:
    from brawlin import practice
    from brawlin.learned import MODEL
    from brawlin.practice import Seen
except ImportError:
    practice = None

READY = LIBRARY.exists() and CARDS.exists()


@unittest.skipIf(practice is None, "no numpy")
class BoardsTest(unittest.TestCase):
    def test_what_is_kept_of_the_games(self):
        long = Seen([(1, True, "a"), (2, False, "b"), (3, True, "c")], [7, 2, 1])
        short = Seen([(1, True, "d"), (2, True, "e")], [7, 6])
        found = practice.packed([long, short])
        self.assertEqual(found["boards"], [["a", "d", "b", "e", "c"]])  # too few to split
        self.assertEqual(found["courses"], [{"left": [7, 2, 1], "final": ["c"]}])

    def test_saved_and_loaded(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x.json.gz"
            practice.save({"boards": [[1]], "courses": []}, path)
            self.assertEqual(practice.load(path), {"boards": [[1]], "courses": []})

    @unittest.skipUnless(RECORDINGS and CARDS.exists(), "no recordings")
    def test_only_games_against_practice_bots_count(self):
        found = practice.learned(RECORDINGS[:12], catalog.load(CARDS))
        self.assertGreater(len(found["boards"][0]), 0)
        self.assertLess(len(found["boards"][0]), 12)

    def test_what_comes_with_the_code(self):
        found = practice.load()
        self.assertGreater(len(found["boards"]), 14)
        self.assertTrue(all(len(boards) >= 15 for boards in found["boards"]))
        for course in found["courses"]:
            self.assertLessEqual(course["left"][-1], 1)
            self.assertTrue(course["final"])


@unittest.skipIf(practice is None, "no numpy")
@unittest.skipUnless(READY, "no engine or no card catalog")
class PlayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        practice.prepare(CARDS, {"finisher": MODEL}, "cpu", 16, 50.0)
        cls.addClassCleanup(practice.self_play.prepare, CARDS, {}, "cpu")

    def test_games_end_with_a_place(self):
        found = practice.play(range(24), "trained")
        self.assertEqual(len(found), 24)
        for place, fights in found:
            self.assertIn(place, range(1, 9))
            self.assertEqual([number for number, _ in fights], [*range(1, len(fights) + 1)])
            self.assertEqual(fights[-1][1], place > 1)  # out by losing, first by winning
        self.assertEqual(practice.play(range(24), "trained"), found)

    def test_a_better_player_ends_higher(self):
        def average(side):
            places = [place for place, _ in practice.play(range(60), side)]
            return sum(places) / len(places)

        self.assertLess(average("trained") + 1, average("finisher"))

    def test_from_other_processes(self):
        score = practice.measure("trained", 6, CARDS, {}, workers=2)
        self.assertEqual((len(score.places), score.failed), (6, 0))
        first, *rest = score.lines()
        self.assertIn("average place", first)
        self.assertTrue(rest)
        with self.assertRaisesRegex(ValueError, "the players are"):
            practice.measure("nobody", 6, CARDS, {})


if __name__ == "__main__":
    unittest.main()
