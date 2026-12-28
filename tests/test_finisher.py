import tempfile
import unittest
from pathlib import Path

from brawlin import catalog
from brawlin.fast import LIBRARY, Engine
from tests.test_capture import CATALOG as CARDS

try:
    import numpy as np

    from brawlin import duel, self_play
    from brawlin.fast_game import FastGame
    from brawlin.fast_player import Mind, Turn
    from brawlin.fast_search import Search
    from brawlin.finisher import Views, agrees, best
    from brawlin.learned import MODEL, TRAINED, Batch, Model, favourite, shipped, softmax
except ImportError:
    np = None
try:
    import torch

    from brawlin import finisher, player_training
    from brawlin.finisher import Pupil, Size
    from brawlin.player import Player
    from brawlin.value import Size as Large
except ImportError:
    torch = None

READY = LIBRARY.exists() and CARDS.exists()


def seen(mind, seeds=3, rounds=4):
    """Views with the chances that this mind gives."""
    found = []
    for seed in range(seeds):
        game = FastGame(mind.engine, seed)
        for _ in range(rounds):
            for seat in game.waiting:
                thought = Turn(mind).think(game.shop(seat))
                found.append((thought.view, thought.chances))
            mind.play_round(game)
    return found


@unittest.skipIf(np is None, "no numpy")
@unittest.skipUnless(READY, "no engine or no card catalog")
class FinishTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine(catalog.load(CARDS))
        cls.mind = Mind(cls.engine, shipped(TRAINED))
        cls.other = Mind(cls.engine, shipped(MODEL))
        cls.search = Search(cls.engine)

    def shop(self, seed):
        game = FastGame(self.engine, seed)
        for _ in range(5):
            self.mind.play_round(game)
        return game.shop(game.waiting[0]), game

    def test_another_one_finishes_the_turn(self):
        """As if it had played from the start, though the options are the player's."""
        differ = 0
        for seed in range(6):
            shop, _game = self.shop(seed)
            given = self.search.values(
                Turn(self.mind), shop, [1, 2], finisher=self.other
            )
            itself = self.search.values(Turn(self.other), shop, [1, 2])
            self.assertEqual(given.tolist(), itself.tolist())
            plain = self.search.values(Turn(self.mind), shop, [1, 2])
            differ += given.tolist() != plain.tolist()
            ends = self.search.ends(
                Turn(self.mind), shop, [1, 2], [0], finisher=self.other
            )
            lines = self.search.start(Turn(self.mind), shop, [1, 2], [0], self.other)
            for end, line in zip(ends[0], lines, strict=True):
                last = line.finish()
                if isinstance(end, float):
                    self.assertEqual(last, end)
                else:
                    self.assertEqual(last.state(), end.state())
        self.assertGreater(differ, 2)

    def test_options_do_not_depend_on_the_weights(self):
        for seed in range(6):
            shop, _game = self.shop(seed)
            one, other = Turn(self.mind), Turn(self.other)
            self.assertEqual(one.options(shop), other.options(shop))

    def test_who_needs_it(self):
        files = {"player": __file__, "finisher": __file__}
        self.assertEqual(self_play.needed(["searcher"], files), files)
        self.assertNotIn("finisher", self_play.needed(["player", "trained"], files))
        self.assertEqual(self_play.needed(["finisher"], files), {"finisher": __file__})
        with self.assertRaisesRegex(FileNotFoundError, "no file for the finisher"):
            self_play.needed(["finisher"], {})

    def test_it_plays_by_itself_too(self):
        self.addCleanup(self_play.prepare, CARDS, {}, "cpu")
        self_play.prepare(CARDS, {"finisher": TRAINED}, "cpu")
        (ahead, wins), = duel.play([3], "finisher", "trained")[0]
        self.assertEqual((ahead, wins), (0, 0.5))  # it is the same one
        self_play.prepare(CARDS, {"finisher": MODEL}, "cpu")
        (ahead, _), = duel.play([3], "finisher", "trained")[0]
        self.assertNotEqual(ahead, 0)

    def test_one_that_knows_other_cards_is_refused(self):
        model = shipped(TRAINED)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "f.npz"
            Model(["", *model.names[:0:-1]], model.network, {}).save(path)
            with self.assertRaisesRegex(ValueError, "other cards"):
                self_play.prepare(CARDS, {"finisher": path}, "cpu")

    def test_views_together_and_apart(self):
        found = seen(self.mind)
        views = Views.joined([Views.of(found[:5]), Views.of(found[5:])])
        self.assertEqual(len(views), len(found))
        some = views.take(np.array([7, 2]))
        self.assertTrue(np.allclose(some.chances, np.concatenate(
            [found[7][1], found[2][1]]
        )))  # fmt: skip
        for row, (view, _) in zip(some.bags, (found[7], found[2]), strict=True):
            for places, bag in zip(row, view.bags, strict=True):
                self.assertEqual(places[places > 0].tolist(), [c for c in bag if c])
        starts = np.cumsum(views.counts) - views.counts
        wanted = [favourite(view, chances) for view, chances in found]
        self.assertEqual((best(views, views.chances) - starts).tolist(), wanted)
        self.assertEqual(agrees(views, views.chances), 1)


@unittest.skipIf(np is None or torch is None, "no torch")
@unittest.skipUnless(READY, "no engine or no card catalog")
class LearnTest(unittest.TestCase):
    def test_torch_and_the_engine_say_the_same(self):
        engine = Engine(catalog.load(CARDS))
        found = seen(Mind(engine, shipped(TRAINED)))
        pupil = Pupil.new(Size(8, 32, 16))
        with torch.no_grad():
            for table in pupil.weights.values():
                table += 0.1 * torch.randn_like(table)
        model = Model(shipped(TRAINED).names, pupil.network(), {})
        mine = pupil.chances(Views.of(found))
        views = [view for view, _ in found]
        batch = Batch(views, len(model.names))
        theirs = softmax(model.network.scores(batch), batch)
        self.assertLess(np.abs(mine - theirs).max(), 1e-3)
        compiled = seen(Mind(engine, model), 1, 1)
        again = pupil.chances(Views.of(compiled))
        theirs = np.concatenate([chances for _, chances in compiled])
        self.assertLess(np.abs(again - theirs).max(), 1e-3)

    def test_it_learns_a_player_and_a_search_uses_it(self):
        engine = Engine(catalog.load(CARDS))
        torch.manual_seed(1)
        player = Player.new(engine, Large(16, 1, 2))
        torch.nn.init.normal_(player.network.score.weight)
        with tempfile.TemporaryDirectory() as folder:
            path, large = Path(folder) / "f.npz", Path(folder) / "player.pt"
            player.save(large)
            *_, last = finisher.train(
                CARDS, path, 6 / 3600, 2, large, size=Size(8, 32, 16), batch=128
            )
            self.assertEqual(last["failed"], 0)
            self.assertGreater(last["agrees"], last["trained agrees"])
            self.assertEqual(Model.load(path).about["steps"], last["steps"])
            *_, now = duel.duel(
                "searcher", "finisher", 4, CARDS, {"player": large, "finisher": path},
                workers=1, tries=1,
            )
            self.assertEqual(now["failed"], 0)
            with self.assertRaisesRegex(ValueError, "only the search"):
                next(player_training.train(
                    "copy", CARDS, large, 1, 1, finisher=path
                ))  # fmt: skip


if __name__ == "__main__":
    unittest.main()
