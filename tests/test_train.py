import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("numpy is not installed") from None

from brawlin import train
from brawlin.learned import MODEL, Batch, Model, Network, softmax
from brawlin.train import Critic, Episode, Trainer, credit, encourage, reward
from tests.test_capture import CATALOG
from tests.test_learned import view

CARDS = 9


def precise(weights):
    return {name: weight.astype(np.float64) for name, weight in weights.items()}


class SlopesTest(unittest.TestCase):
    """Slopes against the change when a weight is moved a little."""

    def setUp(self):
        self.rng = np.random.default_rng(1)
        views = [view(self.rng, rows) for rows in (3, 5, 2, 4)]
        self.batch = Batch(views, CARDS)

    def compare(self, weights, slopes, loss):
        for name, weight in weights.items():
            for _ in range(5):
                spot = tuple(self.rng.integers(size) for size in weight.shape)
                if name == "cards" and weight.ndim == 2 and spot[0] == 0:
                    continue  # "no card" stays zero
                before, losses = weight[spot], []
                for step in (1e-4, -1e-4):
                    weight[spot] = before + step
                    losses.append(loss())
                weight[spot] = before
                slope = (losses[0] - losses[1]) / 2e-4
                with self.subTest(name, spot=spot):
                    self.assertAlmostEqual(slopes[name][spot], slope, delta=2e-3)

    def test_of_the_player(self):
        weights = precise(Network.new(6, 14, CARDS, seed=1).weights)
        weights["score"] = self.rng.normal(size=(48, 1))
        network, batch = Network(weights), self.batch
        rows = batch.starts + [1, 4, 0, 2]
        before = softmax(network.scores(batch), batch)[rows] * [1.0, 0.95, 1.05, 0.5]
        better = np.array([1.0, -0.7, 0.4, 2.0])  # the last one went up too far already

        def loss():
            chance = softmax(network.scores(batch), batch)
            ratio = chance[rows] / before
            held = np.minimum(
                ratio * better,
                np.clip(ratio, 1 - train.CLIP, 1 + train.CLIP) * better,
            )
            spread = -np.add.reduceat(chance * np.log(chance), batch.starts)
            return -(held + train.CURIOSITY * spread).mean()

        slopes, moved = encourage(network, batch, rows, before, better)
        self.assertGreater(moved, 0)
        self.compare(weights, slopes, loss)

    def test_of_the_critic(self):
        critic = Critic(precise(Critic.new(6, CARDS, seed=1).weights))
        critic.weights["guess"] = self.rng.normal(size=(train.CRITIC_HIDDEN, 1))
        ends = np.array([1.0, -1.0, 0.5, 0.0])
        slopes = critic.learn(self.batch, ends)[1]
        self.compare(
            critic.weights, slopes, lambda: critic.learn(self.batch, ends)[0]
        )


class CreditTest(unittest.TestCase):
    def test_the_first_place_is_worth_more(self):
        steps = [reward(place) - reward(place + 1) for place in range(1, 8)]
        self.assertAlmostEqual(steps[0], (1 + train.FIRST) / 4)
        self.assertTrue(all(abs(step - 0.25) < 1e-9 for step in steps[1:]))

    def test_goes_to_the_decision_that_changed_things(self):
        found = credit(np.array([0.0, 0.0, 1.0, 1.0]), 1.0)
        self.assertEqual(found[2:].tolist(), [0, 0])
        self.assertAlmostEqual(found[1], 1)
        self.assertAlmostEqual(found[0], train.FORESIGHT)


class TrainerTest(unittest.TestCase):
    def setUp(self):
        network = Network.new(6, 14, CARDS, seed=1)
        self.trainer = Trainer.fresh(Model([""] * CARDS, network, {}))

    def episodes(self, count, seed):
        """Games in which the players that take the option with the most of one number
        finish first."""
        rng, found = np.random.default_rng(seed), []
        for _ in range(count):
            episode, good = Episode(), 0
            for _ in range(10):
                one = view(rng, 4)
                one.options[:, :10] = 0
                batch = Batch([one], CARDS)
                chance = softmax(self.trainer.model.network.scores(batch), batch)
                row = int(rng.choice(4, p=chance / chance.sum()))
                good += row == one.options[:, 12].argmax()
                episode.views.append(one)
                episode.rows.append(row)
                episode.chances.append(float(chance[row]))
            episode.place = max(1, 8 - good)
            found.append(episode)
        return found

    def test_gets_better_at_what_wins(self):
        small = mock.patch.object(train, "DECISIONS", 100)  # more steps from few games
        small.start()
        self.addCleanup(small.stop)
        before = np.mean([e.place for e in self.episodes(100, seed=99)])
        for n in range(12):
            self.trainer.learn(self.episodes(100, seed=n))
        after = np.mean([e.place for e in self.episodes(100, seed=99)])
        self.assertLess(after, before - 1)

    def test_goes_on_from_a_file_as_if_never_stopped(self):
        self.trainer.learn(self.episodes(20, seed=1))
        self.trainer.remember()
        self.trainer.games = 48
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new" / "training.npz"
            self.trainer.save(path)
            again = Trainer.load(path)
            self.assertEqual([p.name for p in path.parent.iterdir()], [path.name])
        self.assertEqual((again.games, len(again.old)), (48, 2))
        more = self.episodes(20, seed=2)
        for trainer in (self.trainer, again):
            trainer.rng = np.random.default_rng(5)
            trainer.learn(more)
        for name, weight in self.trainer.model.network.weights.items():
            np.testing.assert_array_equal(again.model.network.weights[name], weight)

    def test_the_first_version_always_stays_an_opponent(self):
        first = self.trainer.old[0]
        for _ in range(20):
            self.trainer.remember()
        self.assertEqual(len(self.trainer.old), train.OLD_ONES)
        self.assertIs(self.trainer.old[0], first)


@unittest.skipUnless(CATALOG.exists() and MODEL.exists(), "no card catalog or model")
class PlayTest(unittest.TestCase):
    def test_a_training_game(self):
        train._prepare(CATALOG)
        self.addCleanup(setattr, train, "_tables", None)
        model = Model.load()
        with mock.patch.object(train, "LATE", 0):
            whole = train._play(("test 1", model, model))[0]
        self.assertEqual(len(whole), train.LEARNERS)
        episodes, places = train._play(("test 1", model, model))
        for episode in episodes[train.LEARNERS :]:  # those that started late
            first = round(episode.views[0].state[train.ROUND] * 15)
            self.assertGreater(first, train.LATE_ROUNDS)
        self.assertGreater(len(episodes), train.LEARNERS)
        self.assertEqual(sorted(sum(places.values(), [])), list(range(1, 9)))
        for episode in episodes:
            self.assertEqual(len(episode.views), len(episode.rows))
            self.assertTrue(all(0 < chance <= 1 for chance in episode.chances))

    def test_gives_up_when_every_game_crashes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "training.npz"
            with (
                mock.patch.object(train, "GAMES", 1),
                mock.patch.object(Trainer, "older", lambda trainer: "no model"),
                self.assertRaises(RuntimeError),
            ):
                next(train.train(CATALOG, path, 0.01, workers=1))
            self.assertFalse(path.exists())

    def test_a_round_of_training(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "training.npz"
            with mock.patch.object(train, "GAMES", 1):
                now = next(train.train(CATALOG, path, 0.01, workers=1))
            self.assertEqual(Trainer.load(path).games, 1)
        self.assertEqual((now["round"], now["games"]), (1, 1))
        self.assertGreater(now["late"], 0)


if __name__ == "__main__":
    unittest.main()
