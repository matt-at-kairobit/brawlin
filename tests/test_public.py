"""The queue for public games, against a stand-in on this computer."""

import contextlib
import io
import logging
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from brawlin import __main__, catalog, journal, login, public
from tests.fake_game import CATALOG, FakeGame, text
from tests.fake_server import FakeServer, action
from tests.test_login import ENTITY_TOKEN, TICKET, FakeLogin

ACCOUNT = login.Account(TICKET, ENTITY_TOKEN, "E1")
ENTITY = {"Id": "E1", "Type": "title_player_account"}
NUMBERS = "/Client/GetPlayerStatistics"
ENTER, LOOK = "/Match/CreateMatchmakingTicket", "/Match/GetMatchmakingTicket"
MATCH = "/Match/GetMatch"
LEAVE = "/Match/CancelAllMatchmakingTicketsForPlayer"


class FakeQueue(FakeLogin):
    """Says these things about our tickets, one for each look."""

    def __init__(self, *says, numbers=None, **where):
        super().__init__(**where)
        self.says, self.numbers = list(says) or ["Matched"], numbers or {}
        self.tickets, self.inside = 0, False

    def answer(self, path, headers, body):
        if path in self.override:
            return self.override[path]
        if path == NUMBERS:
            assert headers.get("X-Authorization") == TICKET
            rows = self.numbers.items()
            rows = [{"StatisticName": name, "Value": value} for name, value in rows]
            return 200, {"data": {"Statistics": rows}}
        if path not in (ENTER, LOOK, MATCH, LEAVE):
            return super().answer(path, headers, body)
        assert headers.get("X-EntityToken") == ENTITY_TOKEN
        assert body["QueueName"] == "8P_RANKED_Atlantis"
        if path == ENTER:
            assert not self.inside
            self.tickets, self.inside = self.tickets + 1, True
            return 200, {"data": {"TicketId": f"T{self.tickets}"}}
        if path == LOOK:
            assert body["TicketId"] == f"T{self.tickets}"
            said = self.says.pop(0) if len(self.says) > 1 else self.says[0]
            if said == "Busy":
                return 500, {"error": "Busy", "errorMessage": "later"}
            if said == "Matched":
                return 200, {"data": {"Status": said, "MatchId": "M1"}}
            if said == "WaitingForMatch":
                return 200, {"data": {"Status": said}}
            self.inside = False
            said = {"Status": "Canceled", "CancellationReasonString": said}
            return 200, {"data": said}
        if path == MATCH:
            assert body["MatchId"] == "M1"
            ports = [{"Num": self.game_port, "Name": "game"}]
            where = {"IPV4Address": self.host, "Ports": ports}
            return 200, {"data": {"MatchId": "M1", "ServerDetails": where}}
        assert body["Entity"] == ENTITY
        self.inside = False
        return 200, {"data": {}}

    @property
    def paths(self):
        return [path for path, _, _ in self.requests]


class QueueTest(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)

    def wait(self, server, **options):
        options = {"game_server": "127.0.0.1", "pause": lambda _: None} | options
        with public.waiting(ACCOUNT, server.url) as ticket:
            return public.wait(ticket, **options)

    def test_asks_as_the_game_does(self):
        pauses = []
        with FakeQueue("WaitingForMatch", "Matched", port=1234) as server:
            found = self.wait(server, pause=pauses.append)
        self.assertEqual(found, ("127.0.0.1", 1234))
        self.assertEqual(pauses, [10.0, 10.0])
        self.assertEqual(server.paths, [NUMBERS, ENTER, LOOK, LOOK, MATCH, LEAVE])
        about = {
            "latencies": [{"region": "WestUs", "latency": 100}],
            "playerCount": 1, "rank": 0,
        }  # fmt: skip
        self.assertEqual(server.requests[1][2], {
            "QueueName": "8P_RANKED_Atlantis",
            "Creator": {"Attributes": {"DataObject": about}, "Entity": ENTITY},
            "GiveUpAfterSeconds": 60,
        })  # fmt: skip

    def test_the_rank_is_what_the_game_makes_of_it(self):
        for numbers, rank in (
            ({}, 0),
            ({"ELO": 1000, "Rank": 499}, 700),
            ({"ELO": 1000, "Rank": 500}, 1000),
            ({"ELO": 1000, "Rank": 0, "Crowns": 1}, 1000),
            ({"ELO": 2500, "Rank": 4000}, 1800),
            ({"ELO": 100}, 0),
        ):
            with self.subTest(numbers), FakeQueue(numbers=numbers) as server:
                self.assertEqual(public.rank(ACCOUNT, server.url), rank)

    def test_queues_again_when_the_time_is_up(self):
        with FakeQueue("Timeout", "WaitingForMatch", "Matched") as server:
            self.wait(server)
        self.assertEqual(server.tickets, 2)
        self.assertFalse(server.inside)

    def test_gives_up_and_leaves(self):
        for said, patience, error in (
            ("WaitingForMatch", 0.0, "not enough players"),
            ("Timeout", 0.0, "not enough players"),
            ("Canceled by somebody", 99.0, "turned us away: Canceled by somebody"),
            ("Busy", 99.0, "Busy"),
        ):
            with self.subTest(said), FakeQueue(said) as server:
                with self.assertRaisesRegex(login.LoginError, error):
                    self.wait(server, patience=patience)
                self.assertEqual((server.tickets, server.inside), (1, False))
                self.assertEqual(server.paths[-1], LEAVE)

    def test_a_few_failed_looks_do_not_matter(self):
        with FakeQueue("Busy", "Busy", "Matched") as server:
            self.wait(server)
        self.assertEqual(server.tickets, 1)

    def test_other_game_servers_are_refused(self):
        with FakeQueue(host="10.0.0.1") as server:
            with self.assertRaisesRegex(login.LoginError, "10.0.0.1"):
                self.wait(server, game_server=login.GAME_SERVER)
        self.assertFalse(server.inside)

    def test_strange_answers(self):
        for path, said, error in (
            (ENTER, {}, "no ticket"),
            (MATCH, {"ServerDetails": None}, "unexpected form"),
            (NUMBERS, {"Statistics": [{}]}, "unexpected form"),
        ):
            with self.subTest(path), FakeQueue() as server:
                server.override[path] = 200, {"data": said}
                with self.assertRaisesRegex(login.LoginError, error):
                    self.wait(server)
                self.assertFalse(server.inside)

    def test_leaves_when_interrupted(self):
        with FakeQueue() as server, self.assertRaises(KeyboardInterrupt):
            with public.waiting(ACCOUNT, server.url):
                raise KeyboardInterrupt
        self.assertFalse(server.inside)


class PlayTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        catalog.save(list(CATALOG.values()), self.folder)

    def play(self, web, *flags):
        output = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        waiting, wait = public.waiting, public.wait
        arguments = [
            "brawlin", "play", *flags, "--cards", str(self.folder / "cards.json"),
            "--logs", str(self.folder / "logs"),
        ]  # fmt: skip
        with (
            mock.patch("sys.argv", arguments),
            mock.patch.object(login, "log_in", return_value=ACCOUNT) as log_in,
            mock.patch.object(login, "request_practice") as practice,
            mock.patch.object(public, "waiting", lambda a: waiting(a, web.url)),
            mock.patch.object(
                public, "wait",
                lambda t: wait(t, "127.0.0.1", pause=lambda _: None),
            ),
            mock.patch.multiple(__main__, FASTEST=0.0, PAUSE=0.0),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
        ):  # fmt: skip
            code = __main__.main()
            practice.assert_not_called()
        output.seek(0)
        return code, output.read(), log_in

    def test_a_whole_game_with_people(self):
        game = FakeGame(rounds=2, session=TICKET)
        start = game.start

        def with_a_person():
            other = game.player().replace(text("me"), text("yo"))
            info, ready, heroes = start()
            return [info, action(2, game.player()), action(2, other), ready, heroes]

        game.start = with_a_person
        with (
            FakeServer(TICKET, game=game) as server,
            FakeQueue(port=server.port) as web,
        ):
            code, output, _ = self.play(web, "--public")
        self.assertEqual((code, game.illegal, game.finished), (0, [], True), output)
        self.assertIn("Finished in place 4", output)
        self.assertFalse(web.inside)
        (log,) = (self.folder / "logs").glob("*.jsonl")
        written = log.read_text(encoding="utf-8") + output
        for secret in (TICKET, ENTITY_TOKEN):
            self.assertNotIn(secret, written)
        self.assertEqual(list(journal.read(log))[-1]["placement"], 4)

    def test_not_both_kinds_of_game(self):
        with FakeQueue() as web, self.assertRaises(SystemExit):
            self.play(web, "--public", "--group", "x")
        self.assertEqual(web.requests, [])


if __name__ == "__main__":
    unittest.main()
