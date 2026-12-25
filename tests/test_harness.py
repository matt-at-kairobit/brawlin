import tempfile
import unittest
from pathlib import Path

from brawlin import harness
from brawlin.bot import NotPractice, Stuck
from brawlin.client import Refused
from brawlin.login import LoginError


class RunTest(unittest.TestCase):
    def run_games(self, *results, games=None):
        """Each result is a placement or an error; returns finished and waits."""
        left, self.waits = list(results), []

        def play():
            result = left.pop(0)
            if isinstance(result, BaseException):
                raise result
            return result

        try:
            return harness.run(play, games or len(results), 60.0, self.waits.append)
        finally:
            self.left = left

    def test_a_pause_between_games(self):
        self.assertEqual(self.run_games(3, 1, 8), 3)
        self.assertEqual(self.waits, [60.0, 60.0])
        self.assertEqual(self.run_games(3), 1)
        self.assertEqual(self.waits, [])

    def test_one_failure_costs_one_game(self):
        results = Stuck("quiet"), 2, ConnectionError("lost"), 4
        with self.assertLogs(harness.log, "WARNING"):
            self.assertEqual(self.run_games(*results), 2)
        self.assertEqual(len(self.waits), 3)

    def test_two_failures_in_a_row_end_the_run(self):
        with self.assertLogs(harness.log, "WARNING"), self.assertRaises(Stuck):
            self.run_games(2, ConnectionError("lost"), Stuck("quiet"), 1)
        self.assertEqual(self.left, [1])

    def test_a_failed_last_game_is_an_error(self):
        with self.assertRaises(Stuck):
            self.run_games(2, Stuck("quiet"))

    def test_some_things_end_the_run_at_once(self):
        for error in (
            Refused("no"), LoginError("no"), NotPractice("person"),
            KeyError("a bug"), KeyboardInterrupt(),
        ):  # fmt: skip
            with self.subTest(error), self.assertRaises(type(error)):
                self.run_games(error, 1)
            self.assertEqual(self.left, [1])

    def test_the_limit(self):
        for games in (0, harness.MOST_GAMES + 1):
            with self.assertRaises(ValueError):
                harness.run(self.fail, games)
        self.assertGreaterEqual(harness.PAUSE, 60)  # what we told the operator


class VersionTest(unittest.TestCase):
    def test_covers_the_policy_and_its_weights(self):
        self.assertLessEqual({"policy.py", "habits.json"}, set(harness.DECIDING))

    def test_changes_with_what_decides_the_moves(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            for file in harness.DECIDING:
                (folder / file).write_bytes(b"one\ntwo\n")
            first = harness.version(folder=folder)
            (folder / "login.py").write_text("something else")
            (folder / "policy.py").write_bytes(b"one\r\ntwo\r\n")
            self.assertEqual(harness.version(folder=folder), first)
            seen = {first, harness.version(["login.py"], folder)}
            for file in harness.DECIDING:
                (folder / file).write_text("changed")
                seen.add(harness.version(folder=folder))
            self.assertEqual(len(seen), 2 + len(harness.DECIDING))


if __name__ == "__main__":
    unittest.main()
