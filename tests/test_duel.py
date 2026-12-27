import random
import tempfile
import unittest
from pathlib import Path
from statistics import mean, stdev
from unittest import mock

from brawlin import catalog
from brawlin.fast import LIBRARY, Engine
from tests.test_capture import CATALOG as CARDS

try:
    import numpy as np

    from brawlin import duel
except ImportError:
    np = None
try:
    import torch

    from brawlin.value import Judge, Size
except ImportError:
    torch = None

READY = LIBRARY.exists() and CARDS.exists()


class Critic:
    """Stands in for the network: a plain rule on what it is shown."""

    def __init__(self):
        self.asked = []

    def values(self, positions):
        self.asked.append(len(positions))
        return np.array([seen.player.sum() / 1000 for seen in positions])


@unittest.skipIf(np is None, "no numpy")
@unittest.skipUnless(READY, "no engine or no card catalog")
class DuelTest(unittest.TestCase):
    def setUp(self):
        duel.prepare(CARDS, None, "cpu")
        duel._judge = Critic()

    def test_it_chooses_as_the_look_ahead_does(self):
        rng = random.Random(1)
        for _ in range(200):
            rows = [[rng.gauss(n / 8, 1) for _ in range(16)] for n in range(3)]
            best, lead = 0, 0.0
            for n in (1, 2):
                ahead = [a - b for a, b in zip(rows[n], rows[0], strict=True)]
                if mean(ahead) > max(stdev(ahead) / 4, lead):
                    best, lead = n, mean(ahead)
            self.assertEqual(duel.chosen(np.array(rows)), best)

    def test_games_together_go_as_they_do_alone(self):
        together, counts, failed = duel.play([1, 2], "network", "trained")
        self.assertEqual(failed, 0)
        self.assertGreater(max(duel._judge.asked), 48)  # of more than one game
        alone = [duel.play([seed], "network", "trained")[0][0] for seed in (1, 2)]
        self.assertEqual(together, alone)
        self.assertEqual(list(counts), ["network"])

    def test_the_other_side_gets_the_opposite(self):
        ahead, wins = duel.play([3], "critic", "trained")[0][0]
        behind, losses = duel.play([3], "trained", "critic")[0][0]
        self.assertAlmostEqual(ahead, -behind)
        self.assertAlmostEqual(wins, 1 - losses)

    def test_the_critic_through_the_other_way_plays_the_same(self):
        """Asking for the ends, and judging those, is the same as asking for values."""
        ends, known = duel._search.ends, []

        def judged(turn, shop, worlds, tried):
            found = ends(turn, shop, worlds, tried)
            values = duel._search.values(turn, shop, worlds, tried)
            for n, row in enumerate(found):
                alive = [not isinstance(end, float) for end in row]
                known.extend(values[n][alive])
            return found

        def answer(positions):
            self.assertEqual(len(positions), len(known))
            values = np.array(known)
            known.clear()
            return values

        with mock.patch.object(duel._search, "ends", judged):
            duel._judge = mock.Mock(values=answer)
            one, _, _ = duel.play([4], "network", "trained")
        other, _, _ = duel.play([4], "critic", "trained")
        self.assertEqual(one, other)

    def test_a_broken_game_does_not_stop_the_others(self):
        real = duel._game

        def broken(seed, sides, counts):
            if seed == 1:
                raise RuntimeError("a rule")
            return (yield from real(seed, sides, counts))

        with mock.patch.object(duel, "_game", broken):
            found, _, failed = duel.play([1, 2], "critic", "trained")
        self.assertEqual((len(found), failed), (1, 1))

    def test_sides_have_to_make_sense(self):
        for sides in (("critic", "critic"), ("critic", "somebody")):
            with self.assertRaisesRegex(ValueError, "two different sides"):
                next(duel.duel(*sides, 2, CARDS, "none"))


@unittest.skipIf(np is None or torch is None, "no torch")
@unittest.skipUnless(READY, "no engine or no card catalog")
class NetworkTest(unittest.TestCase):
    def test_a_whole_duel_with_a_network_from_before_moves_left(self):
        engine = Engine(catalog.load(CARDS))
        judge = Judge.new(engine, Size(16, 1, 2))
        torch.nn.init.normal_(judge.network.places.weight)
        with torch.no_grad():  # what a network that ignores the number is like
            judge.network.player.weight.view(16, 2, -1)[:, :, -1] = 0
        duel.prepare(CARDS, None, "cpu")
        shops = [duel.FastGame(engine, seed).shop(0) for seed in range(4)]
        seen = [duel.tokens(shop.state(), shop.shown(), engine) for shop in shops]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "value.pt"
            judge.save(path)
            kept = torch.load(path, weights_only=True)
            old = kept["network"]["player.weight"].view(16, 2, -1)[:, :, :-1]
            kept["network"]["player.weight"] = old.reshape(16, -1)
            kept["layout"][0] = kept["layout"][0][:-1]
            torch.save(kept, path)
            again = Judge.load(path, engine)
            self.assertTrue(np.allclose(judge.values(seen), again.values(seen)))
            with mock.patch.object(duel, "AT_ONCE", 1):
                *_, last = duel.duel("network", "critic", 4, CARDS, path, workers=2)
        self.assertEqual((last["games"], last["failed"]), (4, 0))
        self.assertEqual(list(last["changed"]), ["critic", "network"])


if __name__ == "__main__":
    unittest.main()
