import random
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numpy is not installed") from None

from brawlin import catalog, league
from brawlin.ahead import LookAhead, Rivals, written
from brawlin.bot import BOTS, AheadBot
from brawlin.client import GameClient
from brawlin.fight import Cards
from brawlin.game import Game
from brawlin.learned import TRAINED, LearnedPolicy, options, shipped
from brawlin.moves import legal_moves
from brawlin.protocol import Message, Zone
from brawlin.shop import Stock
from tests.fake_game import CATALOG as FAKE
from tests.fake_game import FakeGame
from tests.fake_server import FakeServer
from tests.test_capture import CATALOG


@unittest.skipUnless(CATALOG.exists(), "no card catalog available")
class LookAheadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = catalog.load(CATALOG)
        cls.stock, cls.cards = Stock(cls.catalog), Cards(cls.catalog)
        bots = [
            LearnedPolicy(cls.catalog, random.Random(n), shipped(TRAINED))
            for n in range(8)
        ]
        cls.game = Game(cls.stock, cls.cards, bots, random.Random(1))
        for _ in range(6):
            cls.game.play_round()
        cls.seat = max(cls.game.alive, key=lambda seat: seat.shop.health)
        cls.seat.shop.next_round()
        cls.state = cls.seat.shop.state

    def policy(self, **changes):
        return LookAhead(self.catalog, random.Random(1), **{"tries": 2, **changes})

    def test_a_board_is_kept_as_it_was(self):
        side = self.seat.shop.side()
        rivals = Rivals(self.stock, {"boards": [[written(side)]], "ends": [-1.0]})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rivals.json.gz"
            rivals.save(path)
            again = Rivals.load(self.stock, path)
        same = again.side(9, random.Random(1))  # later rounds use the last one
        self.assertEqual(written(same), written(side))
        self.assertIsNot(same, again.side(9, random.Random(1)))

    def test_trying_leaves_the_game_alone(self):
        policy, moves = self.policy(), legal_moves(self.state, self.catalog)
        policy._new_round(self.state)
        before = dict(self.state.cards), self.state.gold, dict(policy._played)
        found = options(self.state, moves, policy)
        values = [policy.value(self.state, o, random.Random(3)) for o in found]
        self.assertEqual(
            (dict(self.state.cards), self.state.gold, policy._played), before
        )
        self.assertGreater(len(set(values)), 1)
        self.assertTrue(all(-3 < value < 3 for value in values))
        again = policy.value(self.state, found[0], random.Random(3))
        self.assertEqual(again, values[0])

    def test_plays_whole_turns(self):
        policy = self.policy()
        game = self.game.copy([policy] * 8, random.Random(2))
        shop = next(seat.shop for seat in game.alive if not seat.shop.done)
        for _ in range(60):
            moves = legal_moves(shop.state, self.catalog)
            move = policy.choose(shop.state, moves)
            self.assertIn(move, moves)
            shop.apply(move)
            if shop.done:
                break
        self.assertTrue(shop.done)
        self.assertGreater(len(shop.zone(Zone.CHARACTER)), 0)

    def decide(self, values, **changes):
        """The choice between two options that go like this in each try."""
        policy = self.policy(tries=len(values[0]), **changes)
        tries = {n: iter(found) for n, found in enumerate(values)}
        chances = numpy.array([0.6, 0.4])
        with (
            mock.patch.object(policy, "value", lambda s, o, r: next(tries[o])),
            mock.patch.object(policy, "_row", lambda view, chances: 0),
        ):
            return policy._decide(self.state, [0, 1], None, chances)

    def test_changes_its_mind_only_for_something_clearly_better(self):
        self.assertEqual(self.decide([[0, 1, 0, 1], [1, 2, 1, 2.1]]), 1)
        self.assertEqual(self.decide([[0, 1, 0, 1], [0, 0, 0, 0]]), 0)
        self.assertEqual(self.decide([[0, 0, 0, 0], [2, -1.9, 1, -1]]), 0)


    def test_does_without_when_the_engine_fails(self):
        policy = self.policy()
        chances = numpy.array([0.6, 0.4])
        with (
            mock.patch.object(policy, "value", side_effect=KeyError("a new card")),
            mock.patch.object(policy, "_row", lambda view, chances: 0),
            self.assertLogs("brawlin.ahead", "WARNING"),
        ):
            self.assertEqual(policy._decide(self.state, [0, 1], None, chances), 0)
        self.assertEqual((policy.failed, policy.looked), (1, 0))

    def test_is_in_the_league_and_can_be_played(self):
        rng = random.Random(1)
        self.assertIsInstance(league.PLAYERS["ahead"](self.catalog, rng), LookAhead)
        self.assertEqual(league.FILES["ahead"], AheadBot.files)
        self.assertIs(BOTS["ahead"], AheadBot)
        AheadBot.prepare()
        self.assertIsInstance(AheadBot(mock.Mock(), self.catalog).policy, LookAhead)

    def test_plays_against_the_simulated_server(self):
        timing = {"settle": 0.03, "answer_timeout": 0.5, "phase_timeout": 5.0}
        game = FakeGame(rounds=3, seed=1)
        with FakeServer("t", game=game) as server:
            with GameClient("127.0.0.1", server.port, "t") as client:
                bot = AheadBot(client, FAKE, random.Random(1), **timing)
                # The kept boards have cards that the simulated server does not know.
                empty = {"boards": [[[1, None, [], []]]], "ends": [-1.0]}
                bot.policy.rivals = Rivals(bot.policy.stock, empty)
                bot.play()
                self.assertEqual(client.errors, [])
        self.assertGreater(bot.policy.looked, 0)
        self.assertEqual(bot.policy.failed, 0)
        self.assertEqual(game.illegal, [])
        self.assertTrue(game.finished)


    def test_keeps_the_connection_alive_while_it_thinks(self):
        polls = []
        game = mock.Mock()

        def poll(timeout):
            time.sleep(timeout)
            polls.append(timeout)
            return []

        game.poll.side_effect = poll
        bot = AheadBot(game, self.catalog, random.Random(1))
        bot.state = self.state
        moves = legal_moves(self.state, self.catalog)

        def think(state, moves):
            time.sleep(0.6)
            return moves[0]

        with mock.patch.object(bot.policy, "choose", think):
            self.assertEqual(bot._pick(moves), moves[0])
        self.assertGreater(len(polls), 3)

    def test_drops_a_move_that_is_no_longer_possible(self):
        game, message = mock.Mock(), Message("ModifyGold", {"change": 0})
        inbox = [message]
        game.poll.side_effect = lambda timeout: [inbox.pop()] if inbox else []
        bot = AheadBot(game, self.catalog, random.Random(1))
        applied = []
        bot.state = mock.Mock(phase=self.state.phase, round=3, apply=applied.append)
        with (
            mock.patch.object(bot.policy, "choose", lambda s, m: time.sleep(0.1) or m[0]),
            mock.patch("brawlin.bot.legal_moves", return_value=[]),
        ):
            self.assertIsNone(bot._pick(["a move"]))
        self.assertEqual(applied, [message])


if __name__ == "__main__":
    unittest.main()
