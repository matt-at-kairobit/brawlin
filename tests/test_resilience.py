import json
import logging
import random
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from brawlin import journal, transport
from brawlin.bot import NotPractice, RandomBot, Stuck
from brawlin.client import GameClient, Refused
from brawlin.gamelog import GameLog
from brawlin.session import load
from tests.fake_game import CATALOG, FakeGame, text
from tests.fake_server import FakeServer, action
from tests.test_state import message

TOKEN = "TEST-TOKEN-not-a-real-one"


def drop_at(*numbers, how="close"):
    """Lose the connection right after these commands, counted from 1."""
    count = 0

    def drop(_command):
        nonlocal count
        count += 1
        return how if count in numbers else None

    return drop


class ResilienceTest(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.log = Path(folder.name) / "game.jsonl"

    def play(self, game, prepare=lambda server: None, drop=None, **options):
        options = {
            "settle": 0.03, "answer_timeout": 0.5, "phase_timeout": 2.0,
            "rejoin_delays": (0.01, 0.02, 0.03),
        } | options  # fmt: skip
        with FakeServer(TOKEN, game=game, drop=drop) as server:
            self.server = server
            with journal.Journal(self.log, CATALOG) as log:
                address = "127.0.0.1", server.port, TOKEN
                with GameClient(*address, timeout=0.5, journal=log) as client:
                    prepare(server)
                    return RandomBot(
                        client, CATALOG, random.Random(4), **options
                    ).play()

    def rejoins(self):
        return [r for r in journal.read(self.log) if r["type"] == "rejoin"]

    def test_rejoins_and_finishes(self):
        for away in (False, True):
            with self.subTest(away=away):
                self.log.unlink(missing_ok=True)
                game = FakeGame(rounds=8, seed=2, away=away)
                self.assertEqual(self.play(game, drop=drop_at(6, 15, 24)), 4)
                self.assertEqual(game.illegal, [])
                self.assertTrue(game.left)
                self.assertEqual((self.server.joins, self.server.problems), (4, []))
                self.assertEqual(len(self.rejoins()), 3)
                # The log of an interrupted game still replays and prints.
                for record, state in journal.replay(self.log):
                    expected = journal.plain(journal.snapshot(state), CATALOG)
                    self.assertEqual(record["state"], json.loads(json.dumps(expected)))
                self.assertTrue(list(GameLog(load(self.log), CATALOG).lines()))
                self.assertNotIn(TOKEN, self.log.read_text(encoding="utf-8"))

    def test_rejoins_when_the_server_goes_quiet(self):
        game = FakeGame(rounds=3, seed=2)
        with (
            mock.patch.object(transport, "TIMEOUT_MINIMUM", 0.3),
            mock.patch.object(transport, "TIMEOUT_LIMIT", 2),
        ):
            lose = drop_at(7, how="vanish")
            self.assertEqual(self.play(game, drop=lose, answer_timeout=0.8), 4)
        self.assertEqual((game.illegal, self.server.joins), ([], 2))
        self.assertEqual(self.rejoins()[0]["reason"], "timed out")

    def test_dropped_while_choosing_a_hero(self):
        game = FakeGame(rounds=2, seed=2)
        self.assertEqual(self.play(game, drop=drop_at(1)), 4)
        self.assertEqual(game.illegal, [])

    def test_tries_again_while_the_server_is_down(self):
        def prepare(server):
            server.down = 2

        game = FakeGame(rounds=2, seed=2)
        self.assertEqual(self.play(game, prepare, drop=drop_at(5)), 4)
        self.assertEqual(self.server.joins, 2)
        self.assertEqual([r["delay"] for r in self.rejoins()], [0.01, 0.02, 0.03])

    def test_gives_up_after_the_last_try(self):
        with self.assertRaises(ConnectionError):
            self.play(FakeGame(seed=2), drop=lambda _: "close")
        self.assertEqual(self.server.joins, 4)  # the first one and three more

    def test_does_not_insist_when_turned_away(self):
        def prepare(server):
            server.refuse = True

        with self.assertRaises(Refused):
            self.play(FakeGame(seed=2), prepare, drop=drop_at(5))
        self.assertEqual(len(self.server.tries), 2)

    def test_stops_when_put_in_another_game(self):
        game = FakeGame(rounds=8, seed=2)
        fresh = FakeGame(seed=3)
        game.rejoin = fresh.start
        with self.assertRaisesRegex(Stuck, "different game"):
            self.play(game, drop=drop_at(12))

    def test_a_person_in_the_game_after_rejoining(self):
        game = FakeGame(rounds=8, seed=2)
        rejoin = game.rejoin

        def with_person():
            info, me, *rest = rejoin()
            person = game.player().replace(text("me"), text("yo"))
            return [info, me, action(2, person), *rest]

        game.rejoin = with_person
        with self.assertRaises(NotPractice):
            self.play(game, drop=drop_at(6))

    def test_connection_lost_as_the_game_ends(self):
        # Once with the result on its way out, and once with it lost.
        for lost in (False, True):
            with self.subTest(lost=lost):
                self.log.unlink(missing_ok=True)
                game = FakeGame(rounds=1, seed=2)

                def drop(command):
                    over = command.name == ("Brawl" if lost else "Concede")
                    return "close" if over else None

                self.assertEqual(self.play(game, drop=drop), 4)
                self.assertEqual(self.server.joins, 2 if lost else 1)

    def test_a_game_that_never_ends_is_left(self):
        game = FakeGame(rounds=10_000, seed=2)
        start = time.perf_counter()
        with self.assertRaisesRegex(Stuck, "too long"):
            self.play(game, game_timeout=1.0)
        self.assertLess(time.perf_counter() - start, 3)
        self.assertTrue(game.left)

    def test_a_server_that_never_pauses(self):
        client = mock.Mock(**{"poll.return_value": [message("UpdateLocked", locked=True)]})
        with self.assertRaisesRegex(Stuck, "too long"):
            RandomBot(client, CATALOG, game_timeout=0.1).play()

    def test_a_result_that_arrived_before_the_drop_counts(self):
        lost, over = ConnectionError("lost"), message("EnterResultsPhase", placement=3)
        client = mock.Mock(**{"poll.side_effect": [[over], lost]})
        bot = RandomBot(client, CATALOG)
        with mock.patch.object(bot, "_step", side_effect=lost):
            self.assertEqual(bot.play(), 3)
        client.reconnect.assert_not_called()

    def test_an_interrupted_bot_leaves_the_game(self):
        game = FakeGame(rounds=5, seed=2)
        with mock.patch.object(RandomBot, "choose", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.play(game)
        self.assertTrue(game.left)

    def test_a_network_that_is_down_is_only_packet_loss(self):
        with FakeServer(TOKEN, game=FakeGame()) as server:
            with GameClient("127.0.0.1", server.port, TOKEN) as client:
                real, broken = client._socket, mock.Mock(wraps=client._socket)
                broken.fileno.side_effect = real.fileno
                broken.send.side_effect = OSError(10051, "unreachable")
                broken.recv.side_effect = OSError(10050, "network down")
                client._socket = broken
                until = time.perf_counter() + 0.1
                while time.perf_counter() < until:
                    client.poll(0.02)
                self.assertTrue(broken.send.called and broken.recv.called)
                client._socket = real
                client.poll(0.1)
                self.assertTrue(client.connected)


if __name__ == "__main__":
    unittest.main()
