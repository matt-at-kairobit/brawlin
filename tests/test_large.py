import contextlib
import io
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

try:
    import torch

    from brawlin.large import Brain, LargePolicy
    from brawlin.placing_net import Placer
    from brawlin.player import Player
    from brawlin.value import Size
except ImportError:
    raise unittest.SkipTest("numpy or torch is not installed") from None

from brawlin import __main__, catalog, harness, large, login
from brawlin.bot import BOTS, LargeBot
from brawlin.client import GameClient
from brawlin.fast import LIBRARY, Engine
from brawlin.fight import Cards
from brawlin.game import Game
from brawlin.learned import LearnedPolicy
from brawlin.moves import Move, legal_moves
from brawlin.protocol import Zone
from brawlin.session import load
from brawlin.shop import Stock
from brawlin.state import GameState, Phase
from tests.fake_game import CATALOG, FakeGame
from tests.fake_server import FakeServer
from tests.test_capture import CATALOG as CARDS
from tests.test_capture import RECORDINGS

READY = LIBRARY.exists() and CARDS.exists()


def networks(folder, cards):
    """Files of a small player and a small placer that have learned nothing."""
    engine, small = Engine(cards), Size(16, 1, 2)
    torch.manual_seed(1)
    player, placer = Player.new(engine, small), Placer.new(engine, Size(32, 1, 2))
    torch.nn.init.normal_(player.network.score.weight)
    torch.nn.init.normal_(placer.network.direct.weight)
    files = Path(folder) / "player.pt", Path(folder) / "placer.pt"
    player.save(files[0])
    placer.save(files[1])
    return files


@unittest.skipUnless(READY, "no engine or no card catalog")
class LargePolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.cards = catalog.load(CARDS)
        cls.files = networks(folder.name, cls.cards)
        cls.brain = Brain(cls.cards, *cls.files)

    def policy(self, seed=1):
        return LargePolicy(self.cards, random.Random(seed), self.brain)

    def test_a_whole_game_by_itself(self):
        policies = [self.policy(n) for n in range(4)]
        game = Game(Stock(self.cards), Cards(self.cards), policies, random.Random(3))
        game.play()
        self.assertGreater(sum(policy.asked for policy in policies), 100)
        self.assertEqual(sum(policy.failed for policy in policies), 0)

    def test_everyone_ends_where_the_network_says(self):
        checked = 0
        test = self

        class Watched(LargePolicy):
            def _end(self, state, moves):
                nonlocal checked
                move = super()._end(state, moves)
                if move.kind == "end turn" and len(state.board) > 1:
                    if state.moves_left and state.moves_left > 8:
                        there = {c.id: slot for slot, c in state.board.items()}
                        test.assertEqual(there, self._placed(state))
                        checked += 1
                return move

        policies = [Watched(self.cards, random.Random(n), self.brain) for n in range(2)]
        game = Game(Stock(self.cards), Cards(self.cards), policies, random.Random(4))
        for _ in range(14):
            if not game.over:
                game.play_round()
        self.assertGreater(checked, 3)

    def test_it_only_chooses_what_is_legal(self):
        """The server may refuse something that the engine would do."""
        policy = self.policy()
        game = Game(
            Stock(self.cards), Cards(self.cards), [policy, self.policy()],
            random.Random(5),
        )  # fmt: skip
        shop = game.seats[0].shop
        shop.next_round()
        moves = legal_moves(shop.state, self.cards)
        first = policy.choose(shop.state, moves)
        others = [move for move in moves if move.commands != first.commands]
        self.assertIn(self.policy().choose(shop.state, others), others)

    def test_the_trained_player_helps_when_the_engine_cannot(self):
        policy = self.policy()
        game = Game(Stock(self.cards), Cards(self.cards), [policy] * 2, random.Random(5))
        shop = game.seats[0].shop
        shop.next_round()
        moves = legal_moves(shop.state, self.cards)
        broken = mock.patch.object(large, "shop_from", side_effect=KeyError("what"))
        with broken, self.assertLogs(large.log, "WARNING"):
            self.assertIn(policy.choose(shop.state, moves), moves)
        self.assertEqual((policy.asked, policy.failed), (1, 1))

    def test_it_remembers_what_the_server_does_not_show(self):
        policy = self.policy()
        game = Game(Stock(self.cards), Cards(self.cards), [policy] * 2, random.Random(5))
        shop = game.seats[0].shop
        shop.next_round()
        state = shop.state
        policy.choose(state, legal_moves(state, self.cards))
        spell = next(p for p in self.cards.values() if p.type == "Spell")
        policy._spells, policy._bought = [spell], 2
        seen = policy._shop(state)
        self.assertEqual((seen.spells, seen.bought, seen.spell_used), ([spell], 2, True))
        ours = [i for i in seen.items.values() if i.zone != Zone.SHOP]
        self.assertFalse(any(item.new for item in ours))
        policy._new_round(state)
        self.assertEqual((policy._spells, policy._bought), ([], 0))

    def test_heroes_it_never_trained_with_count_as_average(self):
        stock = Stock(self.cards)
        found = [h for h in stock.pool["Hero"] if h.name in large.UNTRAINED]
        self.assertEqual(len(found), len(large.UNTRAINED))
        average = sum(self.brain.heroes.values()) / len(self.brain.heroes)
        for hero in found:
            self.assertNotIn(hero.uuid, self.brain.heroes)
            self.assertAlmostEqual(self.brain.expected(hero.uuid), average)

    def test_it_remembers_what_its_hero_depends_on(self):
        stock = Stock(self.cards)
        names = "The Fates", "The Sphinx", "Mask", "Mihri, King Lion"
        heroes = [next(h for h in stock.pool["Hero"] if h.name == n) for n in names]
        same = Counter()
        policies = [LargePolicy(self.cards, random.Random(n), self.brain) for n in range(4)]
        game = Game(stock, Cards(self.cards), policies, random.Random(6), heroes)
        for policy, seat in zip(policies, game.seats, strict=True):
            made = policy._shop

            def checked(state, made=made, seat=seat):
                shop, name = made(state), seat.shop.hero.name
                fates = [
                    [gift.params for gift in run.gifts if gift.level < 0]
                    for run in (shop.run, seat.shop.run)
                ]
                self.assertEqual(*fates, name)
                self.assertEqual(shop.run.free_spells, seat.shop.run.free_spells, name)
                same[name] += bool(fates[1] or shop.run.free_spells)
                return shop

            policy._shop = checked
        for _ in range(8):
            game.play_round()
        self.assertGreater(same["The Fates"], 10)
        self.assertGreater(same["The Sphinx"], 0)

    @unittest.skipUnless(RECORDINGS, "no recordings")
    def test_has_a_legal_move_for_what_the_server_really_sends(self):
        found, asked, failed = Counter(), 0, 0
        for path in RECORDINGS[::25]:
            state, policy = GameState(), self.policy()
            for number, event in enumerate(load(path).events):
                if not event.from_server:
                    continue
                state.apply(event.message)
                if number % 10 or state.phase is not Phase.SHOP or not state.player:
                    continue
                if moves := legal_moves(state, self.cards):
                    self.assertIn(policy.choose(state, moves), moves)
                    found["choice" if state.choice else "shop"] += 1
            asked, failed = asked + policy.asked, failed + policy.failed
        self.assertGreater(found["shop"], 300)
        self.assertGreater(found["choice"], 5)
        self.assertLess(failed, asked / 50)


@unittest.skipUnless(LIBRARY.exists(), "no engine")
class LargeBotTest(unittest.TestCase):
    """Only against the simulated server on this computer."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.files = networks(self.folder, CATALOG)

    def test_whole_games_without_an_illegal_move(self):
        timing = {"settle": 0.03, "answer_timeout": 0.5, "phase_timeout": 2.0}
        kind = LargeBot.using(CATALOG, *self.files)
        kind.prepare()
        for seed in range(2):
            game = FakeGame(rounds=5, seed=seed)
            with self.subTest(seed), FakeServer("t", game=game) as server:
                with GameClient("127.0.0.1", server.port, "t") as client:
                    bot = kind(client, CATALOG, random.Random(seed), **timing)
                    bot.play()
                    self.assertEqual(client.errors, [])
                self.assertEqual((game.illegal, server.problems), ([], []))
                self.assertTrue(game.finished)
                self.assertGreater(bot.policy.asked, bot.policy.failed)

    def test_a_game_with_a_turn_timer(self):
        timing = {"settle": 0.03, "answer_timeout": 0.5, "phase_timeout": 2.0}
        timing |= {"timed_pace": 0.05, "spare": 0.4, "people": True}
        kind = LargeBot.using(CATALOG, *self.files)
        kind.prepare()
        game = FakeGame(rounds=3, seed=1, timer=2, fight=0.2, opponent="Ann")
        with FakeServer("t", game=game) as server:
            with GameClient("127.0.0.1", server.port, "t") as client:
                self.assertEqual(kind(client, CATALOG, **timing).play(), 4)
        self.assertEqual((game.illegal, server.problems), ([], []))

    def test_its_version_follows_its_networks(self):
        self.assertIs(BOTS["player"], LargeBot)
        one, other = (LargeBot.using({}, *files) for files in (self.files, self.files[:1]))
        self.assertNotEqual(harness.version(one.files), harness.version(other.files))
        moved = self.folder / "elsewhere"
        moved.mkdir()
        copies = [moved / path.name for path in self.files]
        for path, copy in zip(self.files, copies, strict=True):
            copy.write_bytes(path.read_bytes())
        same = LargeBot.using({}, *copies)
        self.assertEqual(harness.version(one.files), harness.version(same.files))

    def test_without_its_network_it_does_not_even_log_in(self):
        catalog.save(list(CATALOG.values()), self.folder)
        arguments = [
            "brawlin", "play", "--strategy", "player", "--player", "nothing.pt",
            "--cards", str(self.folder / "cards.json"), "--logs", str(self.folder),
        ]  # fmt: skip
        error, out = io.StringIO(), io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        with (
            mock.patch("sys.argv", arguments),
            mock.patch.object(login, "log_in") as log_in,
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(error),
        ):
            self.assertEqual(__main__.main(), 1)
        self.assertIn("cannot play", error.getvalue())
        log_in.assert_not_called()

    def test_it_knows_how_many_moves_it_has_left(self):
        bot = LargeBot.using(CATALOG, *self.files)(mock.Mock(), CATALOG)
        bot.state.phase, bot.state.round, bot._moves_this_turn = Phase.SHOP, 3, 26
        seen = []
        with mock.patch.object(
            bot.policy, "choose", lambda state, _: seen.append(state.moves_left)
        ):
            bot._pick([])
        self.assertEqual(seen, [55 - 26])

    def test_it_takes_the_hero_that_it_expects_most_of(self):
        kind = LargeBot.using(CATALOG, *self.files)
        bot = kind(mock.Mock(), CATALOG, random.Random(1))
        self.assertIsInstance(bot.policy, LearnedPolicy)
        cards = [mock.Mock(template=n) for n in (30, 31, 99)]
        catalog_ = {n: mock.Mock() for n in (30, 31, 99)}
        moves = [Move("skip", ()), *(Move("pick", (), card) for card in cards)]
        with (
            mock.patch.object(bot.policy, "catalog", catalog_),
            mock.patch.object(bot.policy.brain, "heroes", {30: 5.0, 31: 4.0}),
        ):
            self.assertIs(bot._pick(moves).card, cards[1])
            self.assertIs(bot._pick([moves[0], moves[1], moves[3]]).card, cards[2])
            self.assertEqual(bot._pick(moves[:2]).kind, "pick")


if __name__ == "__main__":
    unittest.main()
