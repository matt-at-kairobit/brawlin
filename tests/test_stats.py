import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from brawlin import journal, stats
from brawlin.bot import ShopBot
from brawlin.client import GameClient
from brawlin.evaluate import Evaluator
from brawlin.journal import Journal
from brawlin.stats import Game
from tests.fake_game import CATALOG, ME, FakeGame
from tests.fake_server import FakeServer


def games(places, version="aaaa", strategy="shop", **changes):
    return [
        Game(strategy, version, "", f"{version}{n:04}", place, 9, 300.0, **changes)
        for n, place in enumerate(places)
    ]


class ReadGameTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def play(self, **about):
        timing = {"settle": 0.03, "answer_timeout": 0.5, "phase_timeout": 2.0}
        with FakeServer("token", game=FakeGame(rounds=3)) as server:
            with Journal.create(self.folder, CATALOG, **about) as log:
                address = "127.0.0.1", server.port, "token"
                with GameClient(*address, journal=log) as client:
                    bot = ShopBot(client, CATALOG, random.Random(1), **timing)
                    bot.play()
        return log.path

    def test_a_whole_game(self):
        path = self.play(strategy="shop", strategy_version="ab", label="try")
        game = stats.read_game(path, CATALOG)
        named = game.strategy, game.version, game.label
        self.assertEqual(named, ("shop", "ab", "try"))
        self.assertEqual((game.placement, game.rounds, game.error), (4, 3, None))
        rate, boards = Evaluator(CATALOG), {"turn start": {}, "turn end": {}}
        for record, state in journal.replay(path):
            if record["moment"] in boards:
                strength = rate.board(state.board.values())
                boards[record["moment"]][state.round] = strength
        self.assertEqual(game.strength, boards["turn end"])
        self.assertNotEqual(game.strength, boards["turn start"])
        self.assertEqual(game.moves["end turn"], 3)
        self.assertEqual(stats.load(self.folder, CATALOG), [game])

    def rewrite(self, path, records):
        path.write_text("".join(json.dumps(r) + "\n" for r in records), "utf-8")
        return stats.read_game(path, CATALOG)

    def test_fights_and_trouble(self):
        path = self.play()
        records = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
        kept = [r for r in records if r.get("name") != "BrawlComplete"]

        def fight(winner, draw=False):
            fields = {"winner": winner, "draw": draw}
            return {"type": "received", "name": "BrawlComplete", "fields": fields,
                    "raw": raw, "t": 1}  # fmt: skip

        raw = next(r["raw"] for r in records if r.get("name") == "BrawlComplete")
        extra = [
            fight(ME), fight(ME), fight("bot-1"), fight(ME, draw=True),
            {"type": "move", "kind": "buy", "ignored": True, "t": 1},
            {"type": "rejoin", "t": 1},
        ]  # fmt: skip
        game = self.rewrite(path, [*kept[:-1], *extra, kept[-1]])
        self.assertEqual(game.fights, {"won": 2, "lost": 1, "drawn": 1})
        self.assertEqual((game.ignored, game.rejoins), (1, 1))
        self.assertEqual(game.strategy, "unknown")  # as in our first logs

        cut = self.rewrite(path, kept[:-1])
        self.assertIsNone(cut.placement)
        self.assertIn("cut short", cut.error)
        self.assertEqual(cut.rounds, 3)

    def test_other_files(self):
        path = self.folder / "other.jsonl"
        path.write_text('{"type": "x"}\n')
        with self.assertRaises(ValueError):
            stats.read_game(path, CATALOG)


class NumbersTest(unittest.TestCase):
    def test_margin(self):
        self.assertIsNone(stats.margin([1, 8, 3, 4]))
        # Student's t for 4, 9 and 29 degrees of freedom: 2.776, 2.262, 2.045.
        for size, t in ((5, 2.776), (10, 2.262), (30, 2.045)):
            values = [1.0, 3.0] * (size // 2) + [2.0] * (size % 2)
            exact = t * stats.stdev(values) / size**0.5
            self.assertAlmostEqual(stats.margin(values) / exact, 1, delta=0.03)

    def test_rate_range(self):
        low, high = stats.rate_range(5, 10)
        self.assertAlmostEqual(low, 0.237, places=3)
        self.assertAlmostEqual(high, 0.763, places=3)
        self.assertEqual(stats.rate_range(0, 4)[0], 0)
        self.assertGreater(stats.rate_range(0, 4)[1], 0.4)

    def test_chance(self):
        self.assertGreater(stats.chance([4, 5, 4, 5], [5, 4, 5, 4]), 0.9)
        self.assertLess(stats.chance([8] * 6, [1] * 6), 0.01)
        # 2 of the 20 ways to deal these out are this extreme.
        self.assertAlmostEqual(stats.chance([1, 2, 3], [4, 5, 6]), 0.1, delta=0.02)

    @patch.object(stats, "SHUFFLES", 500)
    def test_no_false_alarms(self):
        """The same bot twice should look different about one time in twenty."""
        rng, alarms = random.Random(1), 0
        for _ in range(100):
            first, second = ([rng.randint(1, 8) for _ in range(15)] for _ in range(2))
            alarms += stats.chance(first, second) < stats.CLEAR
        self.assertLessEqual(alarms, 12)


class ReportTest(unittest.TestCase):
    def report(self, *groups):
        return "\n".join(stats.report([game for group in groups for game in group]))

    def test_one_version(self):
        fights, strength = Counter(won=6, lost=3, drawn=1), {4: 30.0}
        done = games([1, 1, 3, 4, 8], fights=fights, strength=strength)
        lost = [Game("shop", "aaaa", "late", "b", None, 2, 60.0, "Stuck: quiet")]
        text = self.report(done, lost)
        self.assertIn("shop aaaa (late)", text)
        self.assertIn("5 finished, 1 not finished", text)
        self.assertIn("3.4 on average +/-", text)
        self.assertIn("1: 2, 3: 1, 4: 1, 8: 1", text)
        self.assertIn("won        40% (2 of 5)", text)
        self.assertIn("top 4      80% (4 of 5)", text)
        self.assertIn("60% won of 50, 10.0 a game", text)
        self.assertIn("round 4: 30 (5)", text)
        self.assertIn("1x Stuck: quiet", text)
        self.assertNotIn("->", text)

    def test_comparing_versions(self):
        bad, good = games([8, 7, 8, 6, 7] * 2), games([1, 2, 1, 3, 2] * 2, "bbbb")
        self.assertIn("aaaa -> bbbb: 5.4 places better, more than chance",
                      self.report(bad, good))  # fmt: skip
        same = games([8, 7, 8, 6, 6] * 2, "bbbb")
        self.assertIn("0.2 places better, but that could be chance",
                      self.report(bad, same))  # fmt: skip
        lost = [Game("shop", "bbbb", "", "b", None, 2, 60.0, "Stuck: quiet")]
        self.assertIn("5.4 places better", self.report(bad, good, lost))
        worse = games([8] * 10, "cccc")
        self.assertIn("bbbb -> cccc: 6.2 places worse", self.report(bad, good, worse))
        self.assertIn("needs at least 5", self.report(bad, games([1] * 4, "bbbb")))

    def test_what_is_not_compared(self):
        old = games([8] * 9, "-", "unknown")
        text = self.report(old, games([1] * 9), games([1] * 9, "bbbb", "random"))
        self.assertNotIn("->", text)
        self.assertIn("before versions were logged", text)
        self.assertEqual(self.report(), "No games yet.")

    def test_nothing_finished(self):
        text = self.report([Game("shop", "aaaa", "", "a", None, 2, 60.0, "lost")])
        self.assertIn("0 finished, 1 not finished", text)


if __name__ == "__main__":
    unittest.main()
