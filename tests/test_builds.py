import contextlib
import io
import unittest
from unittest import mock

import numpy as np

from brawlin import __main__, commitment, self_play
from brawlin.builds import BUILDS, HERE, LONGEST, Build, bringing, count, pulled, weights
from brawlin.fast import LIBRARY
from brawlin.fast_shop import FastShop
from brawlin.learned import KINDS
from brawlin.self_play import Match
from brawlin.tokens import AT, tokens
from tests import test_themes
from tests.test_capture import CATALOG


@unittest.skipUnless(CATALOG.exists() and LIBRARY.exists(), "no engine or card catalog")
class PulledTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_themes.ThemedTest.setUpClass.__func__(cls)

    def seen(self, board, offers=()):
        """What a player sees, and the row of each card by name."""
        state = test_themes.ThemedTest.shop(
            self, [(name, False, 0) for name in board], 6,
            [(name, False, 0) for name in offers],
        )  # fmt: skip
        shop = FastShop(self.engine, numbers=state)
        seen = tokens(shop.state(), shop.shown(), self.engine)
        rows = {}
        for n, thing in enumerate(seen.things, 1):
            if thing[0] in HERE:
                rows[self.cards[thing[AT["card"]] - 1].name] = n
        return seen, rows

    def chances(self, build, round, seen, options):
        rows = np.array([(KINDS.index(kind), *cards) for kind, *cards in options])
        same = np.full(len(rows), 1 / len(rows))
        return pulled(build, round, seen, rows, same, self.engine)

    def test_wants_the_cards_of_the_build(self):
        seen, at = self.seen(["Angry", "Good Boy"], ["Lordy", "Greedy", "Bearstine"])
        options = [
            ("roll", 0, 0),
            ("buy", at["Lordy"], 0),
            ("buy", at["Greedy"], 0),
            ("buy", at["Bearstine"], 0),
            ("sell", at["Angry"], 0),
            ("sell", at["Good Boy"], 0),
            ("buy", at["Greedy"], at["Angry"]),
            ("buy", at["Bearstine"], at["Angry"]),
        ]
        found = self.chances(Build("dwarves", pull=2.0), 5, seen, options)
        self.assertAlmostEqual(found.sum(), 1)
        rows = np.array([(KINDS.index(kind), *cards) for kind, *cards in options])
        self.assertEqual(bringing(self.engine, "dwarves", seen, rows), [1, 2, 6])
        worth = np.log(found / found[0]) / 2
        np.testing.assert_allclose(worth, [0, 1.5, 1, 0, -1, 0, 0, -1], atol=1e-9)

    def test_only_when_it_is_time(self):
        seen, at = self.seen(["Angry"], ["Greedy"])
        options = [("roll", 0, 0), ("buy", at["Greedy"], 0)]
        self.assertIsNone(self.chances(Build("dwarves", since=6), 5, seen, options))
        self.assertIsNotNone(self.chances(Build("dwarves", since=6), 6, seen, options))
        self.assertIsNone(self.chances(Build("dwarves", pull=0.0), 6, seen, options))
        waiting = Build("dwarves", seen=True)
        self.assertIsNone(self.chances(waiting, 6, seen, options))
        for board, offers in ((["Lordy"], ["Greedy"]), (["Angry"], ["Greedy", "Lordy"])):
            seen, at = self.seen(board, offers)
            options[1] = ("buy", at["Greedy"], 0)
            self.assertIsNotNone(self.chances(waiting, 6, seen, options))

    def test_upgraded_ones_count_too(self):
        for name in BUILDS:
            worth = weights(self.engine, name)
            self.assertEqual(worth[0], 0)
            for card, golden in (("Lordy", True), ("Lordy", False)):
                number = self.names[card, golden] + 1
                self.assertEqual(worth[number] > 1, name == "dwarves")

    def test_the_treasures_of_a_build_count(self):
        number = next(n for n, c in enumerate(self.cards) if c.name == "Crystal Ball") + 1
        for name in BUILDS:
            worth = weights(self.engine, name)[number]
            self.assertEqual(worth, 1.5 if name == "spells" else 0)

    def test_when_it_is_there(self):
        self.assertFalse(Build("scam").there((7, 7, 2), 20))
        build = Build("scam", enough=5)
        for made, rounds, there in (
            ((5, 7, 1), 1, True), ((4, 7, 1), 2, False), ((6, 7, 0), 2, False),
            ((1, 7, 0), LONGEST, True),
        ):  # fmt: skip
            self.assertEqual(build.there(made, rounds), there)

    def test_counts_the_board(self):
        state = test_themes.ThemedTest.shop(
            self, [("Lordy", True, 0), ("Angry", False, 0), ("Good Boy", False, 0)], 6,
            [("Greedy", False, 0)],
        )  # fmt: skip
        self.assertEqual(count(self.engine, "dwarves", state), (2, 3, 1))


@unittest.skipUnless(CATALOG.exists() and LIBRARY.exists(), "no engine or card catalog")
class CommitmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        self_play.prepare(CATALOG, {}, "cpu")

    def test_without_a_pull_it_is_the_same_game(self):
        plain = Match(3, ["trained"] * 8)
        idle = Match(3, ["trained"] * 8, builds={2: Build("dwarves", pull=0.0)})
        self_play.play([plain, idle])
        self.assertEqual(plain.standing, idle.standing)
        self.assertEqual((idle.committed, set(idle.built)), ({}, {2}))

    def test_someone_who_is_committed_gets_the_build(self):
        ways = Build("dwarves", since=4), Build("dwarves", pull=0.0)
        found = commitment.play(range(6), ways, "trained")
        self.assertEqual(found, commitment.play(range(6), ways, "trained"))
        going, idle = zip(*(made for _, made in found), strict=True)
        self.assertEqual({since for *_, since in going}, {4})
        self.assertEqual({since for *_, since in idle}, {0})
        self.assertGreater(sum(m[0] for m in going), 3 * sum(m[0] for m in idle) + 3)
        for places, _ in found:
            self.assertEqual(places[0], places[2])

    def test_the_summary(self):
        build = Build("dwarves"), Build("treants", seen=True)
        found = [
            ([5, 3, 5], [(4, 6, 1, 3), (0, 5, 0, 0)]),
            ([4, 6, 2], [(2, 6, 0, 3), (3, 5, 1, 7)]),
        ]
        one, other = commitment.summary(build, found, 1)
        self.assertEqual((one["place"], one["gained"], one["went for it"]), (4.5, 0, 1))
        self.assertEqual((one["of the build"], one["had its key card"]), (0.5, 0.5))
        self.assertEqual((other["gained"], other["gained then"]), (1, 2))
        self.assertEqual((other["of the build"], other["wins"]), (0.6, 0))
        lines = list(commitment.report([one, other]))
        self.assertTrue(lines[1].startswith("treants   key card seen"))
        self.assertIn("1 games could not", lines[-1])

    def test_the_command(self):
        def run(*flags):
            out, said = io.TextIOWrapper(io.BytesIO(), encoding="utf-8"), io.StringIO()
            arguments = ["brawlin", "builds", *flags, "--cards", str(CATALOG)]
            with (
                mock.patch("sys.argv", arguments),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(said),
            ):
                code = __main__.main()
            out.seek(0)
            return code, out.read(), said.getvalue()

        flags = "--side", "trained", "--games", "4", "--workers", "2"
        code, out, said = run("dwarves", "scam", *flags)
        self.assertEqual((code, len(out.splitlines())), (0, 5), said)
        self.assertIn("4 of 4 games", said)
        code, _, said = run("goblins", *flags)
        self.assertEqual(code, 1)
        self.assertIn("no such build: goblins", said)


if __name__ == "__main__":
    unittest.main()
