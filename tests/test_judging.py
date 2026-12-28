import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

from brawlin import catalog
from brawlin.fast import LIBRARY, Engine
from tests.test_capture import CATALOG as CARDS

try:
    import numpy as np
    import torch

    from brawlin import judging, self_play
    from brawlin.player import Player
    from brawlin.value import Judge, Size, explained
except ImportError:
    torch = None

READY = LIBRARY.exists() and CARDS.exists()


@unittest.skipIf(torch is None, "no torch")
@unittest.skipUnless(READY, "no engine or no card catalog")
class JudgingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine(catalog.load(CARDS))
        self_play.prepare(CARDS, {}, "cpu")
        cls.positions = self_play.copying([1, 2, 3], 0.1)[0].positions

    def test_who_knows_more_is_less_surprised(self):
        places, count = self.positions.places, len(self.positions)
        sure = np.full((count, 8), 0.1 / 7)
        sure[np.arange(count), places - 1] = 0.9
        nothing = np.full((count, 8), 1 / 8)
        rewards = self.positions.rewards
        good, bad = judging.compared(
            [("good", sure, rewards), ("bad", nothing, np.zeros(count))], self.positions
        )
        self.assertAlmostEqual(good.surprise, -np.log(0.9))
        self.assertAlmostEqual(bad.surprise, np.log(8))
        self.assertAlmostEqual(bad.behind, np.log(8) + np.log(0.9))
        self.assertAlmostEqual(good.explained["all"], 1)
        self.assertAlmostEqual(good.behind, 0)

    def test_its_surprise_is_that_of_the_training(self):
        decisions = self_play.copying([1], 0.1)[0]
        player = Player.new(self.engine, Size(16, 1, 2))
        torch.nn.init.normal_(player.network.places.weight)
        chances = player.chances(decisions.positions)
        values = player.values(decisions.positions)
        (one,) = judging.compared([("it", chances, values)], decisions.positions)
        steps = torch.optim.SGD(player.network.parameters(), 0)
        self.assertAlmostEqual(one.surprise, player.study(decisions, steps)["places"], 4)

    def test_games_count_and_not_decisions(self):
        numbers, games = np.array([0.0, 1.0]), np.array([0, 1])
        alone = judging._margin(numbers, games)
        self.assertAlmostEqual(alone, 1.96 * 0.5 / 2**0.5)
        many = judging._margin(np.repeat(numbers, 50), np.repeat(games, 50))
        self.assertAlmostEqual(many, alone)

    def test_games_that_all_end_the_same_explain_nothing(self):
        same = SimpleNamespace(rewards=np.ones(3), rounds=np.array([1, 2, 3]))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            shares = explained(np.zeros(3), same)
        self.assertTrue(np.isnan(shares["all"]))

    def test_a_whole_check(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ("player.pt", "value.pt")]
            for path, kind in zip(paths, (Player, Judge), strict=True):
                kind.new(self.engine, Size(16, 1, 2)).save(path)
            result = judging.judged(paths, 2, CARDS, workers=2, tries=1)
            lines = list(judging.report(result))
            with self.assertRaisesRegex(ValueError, "cannot play"):
                judging.judged(paths[1:], 2, CARDS)
        positions, (player, value, guess) = result
        self.assertGreaterEqual(positions.games.min(), judging.FIRST_SEED)
        for one in (player, value):  # they know nothing yet
            self.assertAlmostEqual(one.surprise, np.log(8), 4)
        self.assertLess(guess.surprise, np.log(8))
        self.assertIn("of 2 new games", lines[0])
        self.assertEqual(len(lines), 4)
        with self.assertRaisesRegex(FileNotFoundError, "there is no no.pt"):
            judging.judged(["no.pt"], 2, CARDS)


if __name__ == "__main__":
    unittest.main()
