import tempfile
import unittest
from math import perm
from pathlib import Path

from brawlin.fast import LIBRARY
from tests.test_capture import CATALOG as CARDS

try:
    import numpy as np
    import torch

    from brawlin import placing
    from brawlin.placing_net import Placer, arrangements
    from brawlin.value import Size
except ImportError:
    torch = None

READY = LIBRARY.exists() and CARDS.exists()


@unittest.skipIf(torch is None, "no torch")
@unittest.skipUnless(READY, "no engine or no card catalog")
class PlacingNetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        placing.prepare(CARDS)
        cls.engine = placing._mind.engine
        rounds = placing.rounds(1)
        cls.shops = [shop for _ in range(6) for shop in next(rounds)[1]]
        cls.lessons, _ = placing.lessons([1], fights=20)

    def new(self) -> Placer:
        return Placer.new(self.engine, Size(32, 1, 2))

    def test_all_ways_to_stand(self):
        for count in range(8):
            found = arrangements(count)
            self.assertEqual(len(np.unique(found, axis=0)), perm(7, count))
            wanted = [*[-1] * (7 - count), *range(count)]
            self.assertTrue((np.sort(found, axis=1) == wanted).all())

    def test_it_places_everyone_and_does_not_care_how_they_stood(self):
        placer = self.new()
        torch.nn.init.normal_(placer.network.direct.weight)
        for shop in self.shops[::7]:
            canonical, now = placing.plain(shop)
            best = placer.best(*placing.seen(canonical))
            self.assertEqual(sorted(best), sorted(now))
            again = placer.best(*placing.seen(placing.plain(canonical)[0]))
            self.assertEqual(best.tolist(), again.tolist())

    def test_the_first_is_the_one_with_the_best_score(self):
        placer, lessons = self.new(), self.lessons
        one = placing.Lessons(*(row[-1:] for row in lessons.__dict__.values()))
        player, things = one.player[0], one.things[0]
        count = int((one.layouts[0, 0] >= 0).sum())
        ranked = placer.ranked(player, things, perm(7, count))
        whole = placing.Lessons(one.player, one.things, ranked[None], one.worth)
        with torch.inference_mode():
            scores = placer.scores(whole)[0].numpy()
        self.assertTrue((np.diff(scores) <= 1e-5).all())

    def test_many_boards_at_once(self):
        placer, some = self.new(), self.lessons.take(slice(0, 40))
        torch.nn.init.normal_(placer.network.direct.weight)
        torch.nn.init.normal_(placer.network.brings.weight)
        together = placer.choose(some.player, some.things)
        alone = [placer.best(*one) for one in zip(some.player, some.things, strict=True)]
        self.assertEqual(together.tolist(), np.array(alone).tolist())

    def test_it_learns_and_is_kept(self):
        placer, lessons = self.new(), self.lessons
        steps = torch.optim.AdamW(placer.network.parameters(), 3e-3)
        before = placer.loss(lessons).item()
        for _ in range(60):
            placer.learn(lessons, steps)
        after = placer.loss(lessons).item()
        self.assertLess(after, before / 2)
        simple = np.var(lessons.worth, axis=1).mean()  # to say the same of all
        self.assertLess(after, 0.9 * simple)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "placer.pt"
            placer.save(path)
            again = Placer.load(path, self.engine)
        self.assertAlmostEqual(again.loss(lessons).item(), after, 5)


if __name__ == "__main__":
    unittest.main()
