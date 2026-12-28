import tempfile
import unittest
from pathlib import Path

from brawlin import catalog
from brawlin.fast import LIBRARY, Engine
from tests.test_capture import CATALOG as CARDS

try:
    import torch

    from brawlin import placing_training
    from brawlin.placing_net import Placer
    from brawlin.value import Size
except ImportError:
    torch = None

READY = LIBRARY.exists() and CARDS.exists()


@unittest.skipIf(torch is None, "no torch")
@unittest.skipUnless(READY, "no engine or no card catalog")
class PlacingTrainingTest(unittest.TestCase):
    def test_it_learns_and_goes_on(self):
        engine = Engine(catalog.load(CARDS))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "placer.pt"

            def train(seconds):
                return list(placing_training.train(
                    CARDS, path, seconds / 3600, 2, "trained", size=Size(32, 1, 2),
                    batch=32, report=2,
                ))  # fmt: skip

            *_, last = train(3)
            self.assertIn("explained", last)
            before = Placer.load(path, engine)
            self.assertEqual(before.about["steps"], last["steps"])
            *_, more = train(before.about["seconds"] + 3)
            after = Placer.load(path, engine)
        self.assertGreater(more["steps"], last["steps"])
        self.assertGreater(more["boards"], last["boards"])
        self.assertGreater(after.about["seeds"], before.about["seeds"])

    def test_the_network_proposes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "placer.pt"
            placing_training.prepare(CARDS, {}, path, "cpu")
            self.addCleanup(placing_training.self_play._nets.clear)
            alone, _ = placing_training.lessons(1, "trained")
            engine = placing_training.self_play._mind.engine
            placer = Placer.new(engine, Size(32, 1, 2))
            torch.nn.init.normal_(placer.network.direct.weight)
            placer.save(path)
            found, failed = placing_training.lessons(1, "trained")
        self.assertEqual(failed, 0)
        self.assertEqual(len(found), len(alone))  # the same games
        for n in range(0, len(found), 9):
            best = placer.best(found.player[n], found.things[n]).tolist()
            self.assertIn(best, found.layouts[n].tolist())

    def test_whose_boards(self):
        with self.assertRaisesRegex(ValueError, "of trained or player"):
            next(placing_training.train(CARDS, "x.pt", 1, 1, "critic"))
        with self.assertRaisesRegex(FileNotFoundError, "there is no y.pt"):
            next(placing_training.train(CARDS, "x.pt", 1, 1, "player", "y.pt"))


if __name__ == "__main__":
    unittest.main()
