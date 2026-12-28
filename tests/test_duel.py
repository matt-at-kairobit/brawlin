import tempfile
import unittest
from pathlib import Path
from unittest import mock

from brawlin import catalog
from brawlin.fast import LIBRARY, Engine
from tests.test_capture import CATALOG as CARDS

try:
    import numpy as np

    from brawlin import duel, self_play
    from brawlin.tokens import tokens
except ImportError:
    np = None
try:
    import torch

    from brawlin.player import Player
    from brawlin.value import Judge, Size
except ImportError:
    torch = None

READY = LIBRARY.exists() and CARDS.exists()


@unittest.skipIf(np is None, "no numpy")
@unittest.skipUnless(READY, "no engine or no card catalog")
class DuelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        self_play.prepare(CARDS, {}, "cpu")

    def test_the_other_side_gets_the_opposite(self):
        (ahead, wins), = duel.play([3], "critic", "trained")[0]
        (behind, losses), = duel.play([3], "trained", "critic")[0]
        self.assertAlmostEqual(ahead, -behind)
        self.assertAlmostEqual(wins, 1 - losses)

    def test_a_broken_game_does_not_count(self):
        real = self_play._round

        def broken(going, *rest):
            if going.match.seed == 1:
                raise RuntimeError("a rule")
            return (yield from real(going, *rest))

        with mock.patch.object(self_play, "_round", broken):
            found, _, failed = duel.play([1, 2], "critic", "trained")
        self.assertEqual((len(found), failed), (1, 1))

    def test_sides_have_to_make_sense(self):
        for sides in (("critic", "critic"), ("critic", "somebody")):
            with self.assertRaisesRegex(ValueError, "two different sides"):
                next(duel.duel(*sides, 2, CARDS, {}))
        with self.assertRaisesRegex(ValueError, "at least one world"):
            next(duel.duel("searcher", "critic", 2, CARDS, {}, tries=0))
        with self.assertRaisesRegex(FileNotFoundError, "there is no nothing.pt"):
            next(duel.duel("player", "critic", 2, CARDS, {"player": "nothing.pt"}))


@unittest.skipIf(np is None or torch is None, "no torch")
@unittest.skipUnless(READY, "no engine or no card catalog")
class NetworkTest(unittest.TestCase):
    def test_a_whole_duel_with_a_network_from_before_moves_left(self):
        engine = Engine(catalog.load(CARDS))
        judge = Judge.new(engine, Size(16, 1, 2))
        torch.nn.init.normal_(judge.network.places.weight)
        with torch.no_grad():  # what a network that ignores the number is like
            judge.network.player.weight.view(16, 2, -1)[:, :, -1] = 0
        shops = [self_play.FastGame(engine, seed).shop(0) for seed in range(4)]
        seen = [tokens(shop.state(), shop.shown(), engine) for shop in shops]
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
            *_, last = duel.duel(
                "network", "critic", 4, CARDS, {"network": path}, workers=2
            )
        self.assertEqual((last["games"], last["failed"]), (4, 0))
        self.assertEqual(list(last["changed"]), ["critic", "network"])


    def test_a_player_against_a_champion(self):
        engine = Engine(catalog.load(CARDS))
        with tempfile.TemporaryDirectory() as folder:
            paths = {name: Path(folder) / f"{name}.pt" for name in ("player", "champion")}
            for seed, name in enumerate(paths):
                torch.manual_seed(seed)
                player = Player.new(engine, Size(16, 1, 2))
                torch.manual_seed(seed)
                torch.nn.init.normal_(player.network.score.weight)
                player.save(paths[name])

            def ahead(networks):
                sides = "player", "champion"
                *_, last = duel.duel(*sides, 4, CARDS, networks, workers=1)
                self.assertEqual((last["games"], last["failed"]), (4, 0))
                return last["places ahead"], last["margin"], last["wins"]

            # With both seats taken by the same one, nobody is ahead in any pair of games.
            same = dict.fromkeys(paths, paths["player"])
            self.assertEqual(ahead(same), (0, 0, 0.5))
            self.assertNotEqual(ahead(paths), (0, 0, 0.5))

    def test_the_search_can_have_other_settings(self):
        engine = Engine(catalog.load(CARDS))
        player = Player.new(engine, Size(16, 1, 2))
        torch.nn.init.normal_(player.network.score.weight)
        torch.nn.init.normal_(player.network.places.weight)

        def changed(path, **settings):
            sides = "searcher", "trained"
            *_, last = duel.duel(
                *sides, 4, CARDS, {"player": path}, workers=2, **settings
            )
            return last["changed"]["searcher"]

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "player.pt"
            player.save(path)
            self.assertLess(changed(path, tries=1, beta=0), 0.1)
            self.assertGreater(changed(path, tries=2, beta=1000), 0.2)


if __name__ == "__main__":
    unittest.main()
