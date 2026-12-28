import contextlib
import io
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numpy is not installed") from None

from brawlin import __main__, catalog, harness, journal, learned, login
from brawlin.bot import BOTS, TrainedBot
from brawlin.client import GameClient
from brawlin.learned import LearnedPolicy, Model, shipped
from brawlin.moves import Move, legal_moves
from brawlin.session import load
from brawlin.state import GameState, Phase
from tests.fake_game import CATALOG, FakeGame
from tests.fake_server import FakeServer
from tests.test_capture import CATALOG as CARDS
from tests.test_capture import RECORDINGS

TICKET, ENTITY_TOKEN = "ticket", "entity"


@unittest.skipUnless(learned.TRAINED.exists(), "no trained player")
class TrainedBotTest(unittest.TestCase):
    """Only against the simulated server on this computer."""

    def test_plays_whole_games_without_an_illegal_move(self):
        timing = {"settle": 0.03, "answer_timeout": 0.5, "phase_timeout": 2.0}
        for seed in range(3):
            game = FakeGame(rounds=5, seed=seed)
            with self.subTest(seed), FakeServer("t", game=game) as server:
                with GameClient("127.0.0.1", server.port, "t") as client:
                    bot = TrainedBot(client, CATALOG, random.Random(seed), **timing)
                    bot.play()
                    self.assertEqual(client.errors, [])
                self.assertEqual(game.illegal, [])
                self.assertEqual(server.problems, [])
                self.assertTrue(game.finished)
                self.assertIn("MoveCard", game.kinds)

    def test_moves_the_server_ignores_do_not_hold_it_up(self):
        timing = {"settle": 0.03, "answer_timeout": 0.2, "phase_timeout": 2.0}
        game = FakeGame(rounds=2, seed=1, ignore=("Lock", "Roll"))
        with FakeServer("t", game=game) as server:
            with GameClient("127.0.0.1", server.port, "t") as client:
                TrainedBot(client, CATALOG, random.Random(1), **timing).play()
        self.assertTrue(game.finished)

    def test_plays_the_trained_player_and_not_the_copy(self):
        client = mock.Mock()
        policy = TrainedBot(client, CATALOG).policy
        self.assertIsInstance(policy, LearnedPolicy)
        self.assertIs(policy.model, shipped(learned.TRAINED))
        self.assertIn("training games", policy.model.about)

    def test_it_knows_how_many_moves_it_has_left(self):
        for name, kind in BOTS.items():
            if name in ("random", "player"):  # test_large.py has the player
                continue
            bot = kind(mock.Mock(), CATALOG)
            bot.state.phase, bot.state.round, bot._moves_this_turn = Phase.SHOP, 3, 26
            seen = []
            with mock.patch.object(
                bot.policy, "choose", lambda state, _: seen.append(state.moves_left)
            ):
                TrainedBot._pick(bot, []) if bot.strategy == "ahead" else bot._pick([])
            self.assertEqual(seen, [55 - 26], bot.strategy)

    def test_it_never_skips_the_choice_of_a_hero(self):
        """The server then gives Iggy, the hero of the tutorial."""
        for kind in (TrainedBot, BOTS["ahead"]):
            bot = kind(mock.Mock(poll=lambda _: []), CATALOG)
            moves = [Move("pick", ()), Move("skip", ())]
            kinds = {bot._pick(moves).kind for _ in range(20)}
            self.assertEqual(kinds, {"pick"}, bot.strategy)

    def test_its_version_follows_its_network(self):
        self.assertEqual(BOTS["trained"].files, ("learned.py", "trained.npz"))
        self.assertNotEqual(harness.version(TrainedBot.files), harness.version())


class CommandTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        catalog.save(list(CATALOG.values()), self.folder)

    def play(self):
        output = io.StringIO()
        out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        arguments = [
            "brawlin", "play", "--strategy", "trained",
            "--cards", str(self.folder / "cards.json"), "--logs", str(self.folder),
        ]  # fmt: skip
        with (
            mock.patch("sys.argv", arguments),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(output),
        ):
            code = __main__.main()
        return code, output.getvalue()

    @unittest.skipUnless(learned.TRAINED.exists(), "no trained player")
    def test_a_game_from_the_command_line(self):
        account = login.Account(TICKET, ENTITY_TOKEN, "E1")
        with FakeServer(TICKET, game=FakeGame(rounds=2, session=TICKET)) as server:
            place = "127.0.0.1", server.port
            with (
                mock.patch.object(login, "log_in", return_value=account),
                mock.patch.object(login, "request_practice", return_value=place),
                mock.patch.multiple(__main__, PACE=0.0, PAUSE=0.0),
            ):
                code, output = self.play()
        self.assertEqual(code, 0, output)
        start = next(journal.read(next(self.folder.glob("*.jsonl"))))
        self.assertEqual(start["strategy"], "trained")
        self.assertEqual(start["strategy_version"], harness.version(TrainedBot.files))

    def test_without_its_network_it_does_not_even_log_in(self):
        missing = self.folder / "nothing.npz"
        with (
            mock.patch.object(learned, "TRAINED", missing),
            mock.patch.object(login, "log_in") as log_in,
        ):
            code, output = self.play()
        self.assertEqual(code, 1)
        self.assertIn("cannot play", output)
        log_in.assert_not_called()


@unittest.skipUnless(
    RECORDINGS and CARDS.exists() and learned.TRAINED.exists(),
    "no recordings, card catalog or trained player",
)
class RealStatesTest(unittest.TestCase):
    def test_has_a_legal_move_for_what_the_server_really_sends(self):
        cards, found = catalog.load(CARDS), Counter()
        for path in RECORDINGS[::20]:
            state = GameState()
            policy = LearnedPolicy(cards, random.Random(1), Model.load(learned.TRAINED))
            for number, event in enumerate(load(path).events):
                if not event.from_server:
                    continue
                state.apply(event.message)
                if number % 10 or state.phase is not Phase.SHOP or not state.player:
                    continue
                if moves := legal_moves(state, cards):
                    self.assertIn(policy.choose(state, moves), moves)
                    found["choice" if state.choice else "shop"] += 1
        self.assertGreater(found["shop"], 500)
        self.assertGreater(found["choice"], 10)


if __name__ == "__main__":
    unittest.main()
