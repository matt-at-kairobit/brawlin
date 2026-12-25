import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from brawlin import league
from brawlin.league import Entrant, beaten, lead, lineup, load, ratings, report
from brawlin.policy import WEIGHTS, ShopPolicy
from tests.test_capture import CATALOG


def game(*order, number=1, engine="now"):
    """A finished game; the entrants from first to last place."""
    seats = [{"entrant": name, "place": p} for p, name in enumerate(order, 1)]
    return {"game": number, "engine": engine, "rounds": 15, "seats": seats}


class EntrantTest(unittest.TestCase):
    def test_reads_changed_weights(self):
        entrant = Entrant.parse("shop:roll=1.5, cast free=0")
        self.assertEqual(entrant.strategy, "shop")
        self.assertEqual(dict(entrant.changes), {"roll": 1.5, "cast free": 0.0})
        self.assertTrue(entrant.name.endswith(":cast free=0,roll=1.5"))

    def test_turns_down_what_it_does_not_know(self):
        for text in ("chess", "shop:rolling=1", "shop:roll=much", "random:roll=1"):
            with self.subTest(text), self.assertRaises(ValueError):
                Entrant.parse(text)

    def test_changed_weights_are_for_that_player_only(self):
        rng = random.Random(1)
        changed = Entrant.parse("shop:roll=9").player({}, rng)
        self.assertEqual(changed.weights["roll"], 9)
        self.assertEqual(changed.weights["triple"], WEIGHTS["triple"])
        self.assertEqual(ShopPolicy({}).weights, WEIGHTS)
        self.assertNotEqual(WEIGHTS["roll"], 9)


class LineupTest(unittest.TestCase):
    def test_everyone_sits_as_often(self):
        seats = Counter(lineup(["a", "b", "c"], random.Random(1)))
        self.assertEqual(sorted(seats.values()), [2, 3, 3])
        self.assertEqual(set(lineup(list("ab"), random.Random(1))), {"a", "b"})

    def test_with_more_than_eight_some_wait(self):
        seats = lineup(list("abcdefghij"), random.Random(1))
        self.assertEqual(len(set(seats)), 8)


class RankingTest(unittest.TestCase):
    def test_counts_who_was_above_whom(self):
        found = beaten(game("a", "b", "a", "c"))
        self.assertEqual(
            found, {("a", "b"): 1, ("a", "c"): 2, ("b", "a"): 1, ("b", "c"): 1}
        )

    def test_ratings_find_the_strengths_back(self):
        # Ten to one is 400 points.
        found = ratings([Counter({("a", "b"): 10000, ("b", "a"): 1000})], ["a", "b"])
        self.assertAlmostEqual(found["a"] - found["b"], 400, delta=2)
        self.assertAlmostEqual(sum(found.values()) / 2, league.MIDDLE)

    def test_who_never_met_compares_through_others(self):
        games = [Counter({("a", "b"): 300, ("b", "a"): 100}),
                 Counter({("b", "c"): 300, ("c", "b"): 100})]  # fmt: skip
        found = ratings(games, ["a", "b", "c"])
        self.assertGreater(found["a"], found["b"])
        self.assertGreater(found["b"], found["c"])

    def test_who_never_loses_still_gets_a_rating(self):
        found = ratings([beaten(game("a", "b"))] * 50, ["a", "b"])
        self.assertLess(found["a"], 3000)

    def test_a_game_is_one_measurement(self):
        games = [game("a", "b", "b", "a"), game("a", "a", "b", "b"), game("b", "c")]
        self.assertEqual(lead(games, "a", "b"), [0, 2])

    def test_report(self):
        games = [game("a", "b", number=n) for n in range(20)]
        games += [game("b", "a", number=n) for n in range(20, 24)]
        crash = {"game": 24, "engine": "now", "error": "KeyError: 7", "seats": []}
        text = "\n".join(report([game("b", "a", engine="old"), *games, crash]))
        self.assertIn("1 games by other versions", text)
        self.assertIn("1x KeyError: 7", text)
        self.assertIn("24 games, 15.0 rounds", text)
        self.assertLess(text.index("\na "), text.index("\nb "))
        self.assertIn("a over b: +0.67 places", text)
        self.assertNotIn("no clear difference", text)

    def test_a_small_lead_is_not_called_clear(self):
        games = [game("a", "b"), game("b", "a")] * 10 + [game("a", "b")]
        self.assertIn("no clear difference", "\n".join(report(games)))

    def test_report_without_games(self):
        self.assertEqual(list(report([])), ["No games yet."])


@unittest.skipUnless(CATALOG.exists(), "no card catalog available")
class PlayTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.results = Path(folder.name) / "new" / "league.jsonl"
        self.random = [Entrant("random"), Entrant.parse("shop")]

    def play(self, games, workers=2):
        return list(league.play(self.random, games, CATALOG, self.results, workers))

    def test_plays_all_games_and_adds_more_later(self):
        played = self.play(7)
        self.assertEqual(sorted(r["game"] for r in played), list(range(1, 8)))
        for record in played:
            self.assertNotIn("error", record)
            places = sorted(seat["place"] for seat in record["seats"])
            self.assertEqual(places, list(range(1, 9)))
        self.play(1)
        numbers = sorted(record["game"] for record in load(self.results))
        self.assertEqual(numbers, list(range(1, 9)))

    def test_a_number_always_gives_the_same_game(self):
        league._prepare(CATALOG)
        self.addCleanup(setattr, league, "_tables", None)
        seats = [(e.name, e) for e in self.random * 4]
        first, second = (league._play_one(5, seats) for _ in range(2))
        self.assertEqual(first["seats"], second["seats"])

    def test_a_crash_is_recorded(self):
        league._prepare(CATALOG)
        self.addCleanup(setattr, league, "_tables", None)
        seats = [(e.name, e) for e in self.random * 4]
        with mock.patch.object(league.Chance, "choose", side_effect=KeyError("x")):
            record = league._play_one(5, seats)
        self.assertEqual(record["error"], "KeyError: 'x'")
        self.assertEqual(len(record["seats"]), 8)

    def test_needs_two_different_entrants(self):
        with self.assertRaises(ValueError):
            list(league.play([Entrant("random")] * 2, 1, CATALOG, self.results))


if __name__ == "__main__":
    unittest.main()
