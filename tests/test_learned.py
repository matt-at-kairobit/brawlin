import random
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("numpy is not installed") from None

from brawlin import catalog, imitate
from brawlin.fight import Cards
from brawlin.game import Game
from brawlin.imitate import Decision, taken
from brawlin.learned import (
    KINDS, MODEL, TRAINED, Batch, Encoder, LearnedPolicy, Model, Network, Option, View,
    favourite, options, shipped, softmax,
)  # fmt: skip
from brawlin.moves import Move, legal_moves
from brawlin.policy import ShopPolicy
from brawlin.protocol import Zone
from brawlin.shop import Shop, Stock
from brawlin.shop_replay import Action
from brawlin.state import GameState
from tests.test_capture import CATALOG as CARDS
from tests.test_capture import RECORDINGS
from tests.test_game import ALL, CATALOG, NOBODY
from tests.test_state import card, shop_phase

CHARACTER, HAND, SHOP = Zone.CHARACTER, Zone.HAND, Zone.SHOP


def view(rng, rows, columns=14, cards=9):
    """A made-up decision; the first columns say what kind each option is."""
    table = rng.normal(size=(rows, columns)).astype(np.float32)
    table[:, : len(KINDS)] = np.eye(len(KINDS))[rng.integers(len(KINDS), size=rows)]
    bags = tuple(tuple(rng.integers(1, cards, size=n).tolist()) for n in (3, 2, 0, 4, 1))
    state = rng.normal(size=6).astype(np.float32)
    ours, targets = rng.integers(0, cards, size=(2, rows))
    return View(state, bags, table, ours, targets)


class OptionsTest(unittest.TestCase):
    def setUp(self):
        self.shop = Shop(Stock(CATALOG), NOBODY, random.Random(1))
        self.shop.next_round()
        for item in self.shop.zone(SHOP).values():
            del self.shop.items[item.id]

    def put(self, name, zone, slot, golden=False):
        known = next(p for p in ALL if p.name == name and p.golden == golden)
        return self.shop.add(known, zone, slot)

    def found(self):
        self.shop.show()
        state = self.shop.state
        moves = legal_moves(state, CATALOG)
        return state, options(state, moves, ShopPolicy(CATALOG))

    def test_one_way_to_buy_for_the_board_and_one_for_the_hand(self):
        cat = self.put("Cat", SHOP, 0)
        kinds = Counter(o.kind for o in self.found()[1] if o.card and o.card.id == cat.id)
        self.assertEqual(kinds, {"buy": 1, "keep": 1})

    def test_on_a_full_board_the_hand_can_replace_anyone(self):
        ours = [self.put("Cat", CHARACTER, n, golden=True).id for n in range(7)]
        pig = self.put("Pig", HAND, 0)
        plays = [o for o in self.found()[1] if o.kind == "play"]
        self.assertEqual({o.card.id for o in plays}, {pig.id})
        self.assertEqual({o.target.id for o in plays}, set(ours))
        self.assertTrue(all(o.move.slot == o.target.slot for o in plays))

    def test_a_locked_shop_is_not_opened_again(self):
        self.assertIn("lock", {o.kind for o in self.found()[1]})
        self.shop.locked = True
        self.assertNotIn("lock", {o.kind for o in self.found()[1]})

    def test_recorded_actions_are_among_the_options(self):
        cat, pig = self.put("Cat", SHOP, 0), self.put("Pig", HAND, 0)
        state, found = self.found()
        keys = {o.key for o in found}
        for action, kind in (
            (Action("buy", cat.id, CHARACTER, 3), "buy"),
            (Action("buy", cat.id, HAND, 2), "keep"),
            (Action("move", pig.id, CHARACTER, 0), "play"),
            (Action("sell", pig.id), "sell"),
            (Action("roll"), "roll"),
            (Action("end turn"), "end turn"),
        ):
            with self.subTest(action):
                key = taken(state, action)
                self.assertEqual(key[0], kind)
                self.assertIn(key, keys)

    def test_moving_on_the_board_is_not_learned(self):
        cat = self.put("Cat", CHARACTER, 0)
        state, _ = self.found()
        self.assertIsNone(taken(state, Action("move", cat.id, CHARACTER, 4)))

    def test_the_view_has_a_row_for_each_option(self):
        self.put("Cat", SHOP, 0)
        self.put("Pig", CHARACTER, 0)
        state, found = self.found()
        names = imitate.names(CATALOG)
        seen = Encoder(CATALOG, names).view(state, found)
        self.assertEqual(len(seen.options), len(found))
        self.assertTrue(np.isfinite(seen.options).all())
        self.assertEqual(seen.bags[0], (names.index("Pig"),))


@unittest.skipUnless(CARDS.exists() and TRAINED.exists(), "no cards or trained player")
class MistakesTest(unittest.TestCase):
    """What it did in live games and is not allowed to do any more."""

    def setUp(self):
        self.cards = catalog.load(CARDS)
        self.policy = LearnedPolicy(self.cards, random.Random(1), shipped(TRAINED))

    def wasteful(self, kind, name, target=None, number=19, health=5, others=("Good Boy",)):
        state = GameState()
        state.apply(shop_phase(number))
        state.players[state.me] = replace(state.player, health=health)

        def put(item, zone, slot):
            name, golden, attack, power = item
            template = next(p.uuid for p in self.cards.values()
                            if p.name == name and p.golden == golden)  # fmt: skip
            new = card(f"{zone:x}{slot}".ljust(32, "0"), zone, slot, template=template,
                       golden=golden, attack=attack, health=power)  # fmt: skip
            state.cards[new.id] = new
            return new

        for slot, other in enumerate(others, 1):
            put((other, False, 8, 9), CHARACTER, slot)
        first = put(name, SHOP if kind == "cast" else CHARACTER, 0)
        aim = put(target, CHARACTER, 0) if target else None
        move = Move(kind, (), first, target=aim)
        return self.policy._wasteful(Option(kind, move, first, aim), state)

    def test_the_strongest_is_not_for_sale(self):
        best = ("Hercules", True, 59, 57)
        self.assertTrue(self.wasteful("sell", best))
        self.assertFalse(self.wasteful("sell", best, number=5))  # still building
        self.assertFalse(self.wasteful("sell", best, others=()))  # nothing else to sell
        self.assertFalse(self.wasteful("sell", ("Blind Mouse", False, 2, 2)))

    def test_no_transforming_for_the_worse(self):
        shard = ("Shard of the Ice Queen", False, 0, 0)
        self.assertTrue(self.wasteful("cast", shard, ("Gingerbread Knight", True, 45, 33)))
        self.assertFalse(self.wasteful("cast", shard, ("Ogre Princess", False, 4, 2)))


class NetworkTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.views = [view(rng, rows) for rows in (3, 5, 2)]
        self.network = Network.new(6, 14, 9, seed=1)
        for name, weight in self.network.weights.items():
            self.network.weights[name] = weight.astype(np.float64)
        self.network.weights["score"] = rng.normal(size=(48, 1))

    def test_the_slopes_are_right(self):
        """Against the change in the loss when a weight is moved a little."""
        batch, chosen = Batch(self.views, 9), np.array([1, 3, 9])
        slopes = self.network.learn(batch, chosen)[1]
        rng = np.random.default_rng(2)
        for name, weight in self.network.weights.items():
            for _ in range(6):
                spot = tuple(rng.integers(size) for size in weight.shape)
                if name == "cards" and spot[0] == 0:
                    continue  # "no card" stays zero
                before, losses = weight[spot], []
                for step in (1e-4, -1e-4):
                    weight[spot] = before + step
                    losses.append(self.network.learn(batch, chosen)[0])
                weight[spot] = before
                slope = (losses[0] - losses[1]) / 2e-4
                with self.subTest(name, spot=spot):
                    self.assertAlmostEqual(slopes[name][spot], slope, delta=2e-3)

    def test_other_decisions_in_a_batch_make_no_difference(self):
        alone = [self.network.scores(Batch([v], 9)) for v in self.views]
        together = self.network.scores(Batch(self.views, 9))
        np.testing.assert_allclose(np.concatenate(alone), together, rtol=1e-5)

    def test_chances_add_up_for_each_decision(self):
        batch = Batch(self.views, 9)
        chances = softmax(np.arange(10.0) * 100, batch)
        np.testing.assert_allclose(np.add.reduceat(chances, batch.starts), 1)

    def test_the_likeliest_kind_goes_first(self):
        one = view(np.random.default_rng(1), 4)
        one.options[:, : len(KINDS)] = np.eye(len(KINDS))[[2, 3, 3, 3]]
        self.assertEqual(favourite(one, np.array([0.4, 0.15, 0.25, 0.2])), 2)
        self.assertEqual(favourite(one, np.array([0.7, 0.1, 0.1, 0.1])), 0)

    def test_saves_and_loads(self):
        model = Model(["", "Cat"], self.network, {"games": 3})
        with tempfile.TemporaryDirectory() as folder:
            model.save(Path(folder) / "model.npz")
            again = Model.load(Path(folder) / "model.npz")
        self.assertEqual((again.names, again.about), (model.names, model.about))
        batch = Batch(self.views, 9)
        np.testing.assert_allclose(
            again.network.scores(batch), self.network.scores(batch), rtol=1e-3
        )

    def test_learns_a_simple_rule(self):
        rng, decisions = np.random.default_rng(3), []
        for game in range(400):
            one = view(rng, 4)
            one.options[:, : len(KINDS)] = np.eye(len(KINDS))[2]
            best = int(one.options[:, 12].argmax())
            decisions.append(Decision(game, 1, "roll", one, best, (best,)))
        practice, _, test = imitate.split(decisions)
        network, _ = imitate.train(practice, [""] * 9, epochs=25)
        self.assertGreater(imitate.judge(network, test, 9).right, 0.75)

    def test_games_are_never_split(self):
        one = view(np.random.default_rng(1), 2)
        decisions = [Decision(n // 4, 1, "roll", one, 0, (0,)) for n in range(80)]
        games = [{d.game for d in part} for part in imitate.split(decisions)]
        self.assertEqual(sum(map(len, games)), len(set.union(*games)))
        self.assertTrue(all(games))


@unittest.skipUnless(CARDS.exists() and MODEL.exists(), "no card catalog or model")
class ShippedModelTest(unittest.TestCase):
    def test_plays_a_whole_game(self):
        cards = catalog.load(CARDS)
        players = [
            (LearnedPolicy, ShopPolicy)[n % 2](cards, random.Random(n)) for n in range(8)
        ]
        game = Game(Stock(cards), Cards(cards), players, random.Random(1))
        self.assertEqual([s.place for s in game.play()], list(range(1, 9)))

    @unittest.skipUnless(RECORDINGS, "no recordings available")
    def test_agrees_with_recorded_decisions(self):
        cards, missed = catalog.load(CARDS), Counter()
        found = list(imitate.collect(RECORDINGS[::20], cards, missed=missed))
        self.assertGreater(len(found), 300)
        self.assertLess(missed.total(), 0.01 * len(found))
        model = Model.load()
        self.assertEqual(model.names, imitate.names(cards))
        score = imitate.judge(model.network, found, len(model.names))
        self.assertGreater(score.right, 0.5)


if __name__ == "__main__":
    unittest.main()
