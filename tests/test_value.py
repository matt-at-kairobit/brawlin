import tempfile
import unittest
from pathlib import Path

from brawlin import catalog
from brawlin.fast import LIBRARY, Engine
from brawlin.fast_game import FastGame
from tests.test_capture import CATALOG as CARDS

try:
    import numpy as np

    from brawlin import value_games
    from brawlin.fast_player import Mind
    from brawlin.learned import TRAINED, shipped
    from brawlin.tokens import AT, KINDS, THING, TRIBE_BITS, Tokens, tokens
except ImportError:
    np = None
try:
    import torch

    from brawlin import value
    from brawlin.value import Judge, Size, explained, fitted, padded
except ImportError:
    torch = None

READY = LIBRARY.exists() and CARDS.exists()


@unittest.skipIf(np is None, "no numpy")
@unittest.skipUnless(READY, "no engine or no card catalog")
class GamesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine(catalog.load(CARDS))
        cls.mind = Mind(cls.engine, shipped(TRAINED))
        value_games.prepare(CARDS)

    def test_round_by_round_is_the_same_game(self):
        whole, parts = FastGame(self.engine, 7), FastGame(self.engine, 7)
        moves, rounds = 0, []
        while not parts.over:
            rounds.append(parts.table().round)
            moves += self.mind.play_round(parts)
        self.assertEqual(self.mind.finish(whole), moves)
        self.assertEqual(whole.table(), parts.table())
        self.assertEqual(rounds, list(range(1, len(rounds) + 1)))

    def test_loose_players_play_other_games(self):
        def played(loose, seed):
            game = FastGame(self.engine, 7)
            while not game.over:
                self.mind.play_round(game, loose, 100 * seed + game.table().round)
            return game.table()

        self.assertEqual(played(30, 1), played(30, 1))
        self.assertNotEqual(played(30, 1), played(30, 2))
        self.assertNotEqual(played(30, 1), played(0, 1))
        self.assertEqual(played(0, 1), played(0, 2))

    def test_positions_know_how_the_game_ended(self):
        found, failed = value_games.play([1, 2], critic=True)
        self.assertEqual(failed, 0)
        self.assertEqual(found.counts.sum(), len(found.things))
        self.assertTrue(np.isfinite(found.critic).all())
        for seed in (1, 2):
            first = found.places[(found.games == seed) & (found.rounds == 1)]
            self.assertEqual(sorted(first), list(range(1, 9)))
            last = found.rounds[found.games == seed].max()
            late = found.places[(found.games == seed) & (found.rounds == last)]
            self.assertEqual(sorted(late), list(range(1, len(late) + 1)))
        # The old critic knows something, so everything is with the right player.
        self.assertGreater(np.corrcoef(found.critic, found.rewards)[0, 1], 0.2)

    def test_some_positions_can_be_taken(self):
        found, _ = value_games.play([1])
        chosen = np.array([5, 0, 30])
        some = found.take(chosen)
        ends = np.cumsum(found.counts)
        things = [found.things[ends[n] - found.counts[n] : ends[n]] for n in chosen]
        self.assertTrue(np.array_equal(some.things, np.concatenate(things)))
        self.assertTrue(np.array_equal(some.player, found.player[chosen]))
        both = value_games.Positions.joined([some, found])
        self.assertEqual(len(both), len(found) + 3)
        few, _ = value_games.play([1], keep=0.5)
        self.assertLess(len(few), 0.7 * len(found))


@unittest.skipIf(np is None or torch is None, "no torch")
@unittest.skipUnless(READY, "no engine or no card catalog")
class NetworkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine(catalog.load(CARDS))
        value_games.prepare(CARDS)
        cls.found, _ = value_games.play([1, 2])
        cls.judge = Judge.new(cls.engine, Size(32, 2, 4))
        torch.nn.init.normal_(cls.judge.network.places.weight)  # so that it has opinions

    def test_its_inputs_still_tell_everything(self):
        """Every number can be read back from what goes into the first layer."""
        things = torch.from_numpy(self.found.things.astype(np.int64))
        things = torch.cat([things, things])  # with tribes that changed, and big numbers
        half = len(things) // 2
        things[half:, AT["tribes"]] = torch.randint(0, 1 << TRIBE_BITS, (half,))
        things[half:, AT["attack"]] = torch.randint(-5, 100_000, (half,))
        inputs = self.judge.network.inputs(things)
        count = len(value.NUMBERS)
        back = things.clone()
        back[:, value.NUMBERS] = (inputs[:, :count] * value.SCALE).round().long()
        changed, bits = inputs[:, 2 * count], inputs[:, 2 * count + 1 :].long()
        tribes = (bits << torch.arange(TRIBE_BITS)).sum(1)
        back[:, AT["tribes"]] = torch.where(changed > 0, tribes, -1)
        self.assertTrue(torch.equal(back, things))
        # The rest are the kind and the cards, which choose vectors of their own.
        others = set(range(len(THING))) - {*value.NUMBERS, AT["tribes"]}
        self.assertEqual(others, {AT["kind"], AT["card"], AT["before"]})
        player = torch.from_numpy(self.found.player)
        seen = value.seen(player)[:, : player.shape[1]]
        self.assertTrue(torch.equal((seen * value.SCALE).round().int(), player))

    def test_every_part_of_a_thing_matters(self):
        shop = FastGame(self.engine, 1).shop(0)
        one = tokens(shop.state(), shop.shown(), self.engine)
        at = int(np.flatnonzero(one.things[:, 0] == KINDS.index("shop"))[0])
        before = self.judge.values([one])[0]
        for name in THING:
            things = one.things.copy()
            things[at, AT[name]] += 1
            after = self.judge.values([Tokens(one.player, things)])[0]
            self.assertNotAlmostEqual(before, after, 7, name)

    def test_order_and_company_do_not_matter(self):
        alone = self.judge.values(self.found.take(np.array([40])))[0]
        together = self.judge.values(self.found)
        self.assertAlmostEqual(together[40], alone, 5)
        one = self.found.take(np.array([40]))
        mixed = np.random.default_rng(0).permutation(one.things)
        self.assertAlmostEqual(
            self.judge.values([Tokens(one.player[0], mixed)])[0], alone, 5
        )
        _, things, empty = padded(self.found)
        self.assertEqual((~empty).sum(), len(self.found.things))
        self.assertEqual(things.shape[1], self.found.counts.max())

    def test_it_learns_and_can_be_kept(self):
        judge = Judge.new(self.engine, Size(32, 1, 4))
        steps = torch.optim.AdamW(judge.network.parameters(), 3e-3)
        some = self.found.take(np.arange(0, len(self.found), 4))
        first = judge.learn(some, steps)
        self.assertAlmostEqual(first, np.log(8), 3)  # it knows nothing yet
        for _ in range(60):
            last = judge.learn(some, steps)
        self.assertLess(last, first / 2)
        self.assertGreater(explained(judge.values(some), some)["all"], 0.5)
        judge.steps = steps.state_dict()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "value.pt"
            judge.save(path)
            again = Judge.load(path, self.engine)
            other = Engine(dict(list(catalog.load(CARDS).items())[:-1]))
            with self.assertRaisesRegex(ValueError, "another card catalog"):
                Judge.load(path, other)
        self.assertTrue(np.allclose(judge.values(some), again.values(some)))
        self.assertEqual(again.steps.keys(), judge.steps.keys())

    def test_how_much_is_explained(self):
        ends = self.found.rewards
        self.assertAlmostEqual(explained(ends, self.found)["all"], 1)
        self.assertAlmostEqual(
            explained(np.full(len(ends), ends.mean()), self.found)["all"], 0
        )
        self.assertAlmostEqual(
            explained(fitted(3 * ends + 2, self.found), self.found)["8-14"], 1
        )

    def test_a_short_training_goes_on_where_it_stopped(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "value.pt"
            seconds = steps = 0
            for _ in range(2):
                hours = (seconds + 1) / 3600  # more than the time so far
                *_, last = value.train(
                    CARDS, path, hours, 2, size=Size(16, 1, 2), batch=64, pool=256,
                    check_games=2,
                )  # fmt: skip
                about = Judge.load(path, self.engine).about
                self.assertGreaterEqual(about["seconds"], seconds + 1)
                self.assertGreater(about["steps"], steps)
                self.assertEqual(last["steps"], about["steps"])
                seconds, steps = about["seconds"], about["steps"]
            with self.assertRaisesRegex(ValueError, "another size"):
                next(value.train(CARDS, path, 1, 1, size=Size(32, 1, 2)))


if __name__ == "__main__":
    unittest.main()
