import contextlib
import io
import json
import random
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from brawlin import __main__, catalog, harness, journal, login
from brawlin.bot import NotPractice, RandomBot
from brawlin.client import GameClient
from tests.fake_game import CATALOG, FakeGame, text
from tests.fake_server import FakeServer, action

TICKET = "TEST-TICKET-not-a-real-one"
ENTITY_TOKEN = "TEST-ENTITY-TOKEN"
EMAIL, PASSWORD = "bot@example.com", "TEST-PASSWORD"


class FakeLogin:
    """The HTTPS calls, over plain HTTP on this computer."""

    def __init__(self, host="127.0.0.1", port=7777):
        self.requests, self.tokens = [], set()
        self.host, self.game_port = host, port
        self.override = {}  # path -> (status, answer)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                size = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(size))
                outer.requests.append((self.path, dict(self.headers), body))
                status, answer = outer.answer(self.path, self.headers, body)
                data = json.dumps(answer).encode()
                self.send_response(status)
                if status == 302:
                    self.send_header("Location", outer.url + "/elsewhere")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # only a followed redirect gets here
                outer.requests.append((self.path, dict(self.headers), None))
                self.send_error(404)

            def log_message(self, *_):
                pass

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"

    def answer(self, path, headers, body):
        if path in self.override:
            return self.override[path]
        if path == "/Client/LoginWithCustomID":
            if body["CustomId"] not in self.tokens or body["CreateAccount"]:
                error = {"error": "AccountNotFound", "errorMessage": "User not found"}
                return 400, error
            return self.account()
        if path == "/Client/LoginWithEmailAddress":
            if (body["Email"], body["Password"]) != (EMAIL, PASSWORD):
                error = {"error": "InvalidEmailOrPassword", "errorMessage": "no"}
                return 401, error
            return self.account()
        if path == "/Client/LinkCustomID":
            if headers.get("X-Authorization") != TICKET:
                return 401, {"error": "NotAuthenticated", "errorMessage": "no"}
            self.tokens.add(body["CustomId"])
            return 200, {"data": {}}
        if headers.get("X-EntityToken") != ENTITY_TOKEN:
            return 401, {"error": "NotAuthenticated", "errorMessage": "no"}
        ports = [{"Num": self.game_port, "Name": "game"}]
        return 200, {"data": {"IPV4Address": self.host, "Ports": ports}}

    @staticmethod
    def account():
        entity = {"EntityToken": ENTITY_TOKEN, "Entity": {"Id": "E1"}}
        return 200, {"data": {"SessionTicket": TICKET, "EntityToken": entity}}

    def __enter__(self):
        threading.Thread(target=self._server.serve_forever, args=(0.02,)).start()
        return self

    def __exit__(self, *_):
        self._server.shutdown()
        self._server.server_close()


class LoginTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.file = self.folder / "data" / "account.txt"

    def sign_in(self, server):
        login.remember(EMAIL, PASSWORD, self.file, server.url)
        return login.log_in(self.file, server.url)

    def test_asks_only_for_practice(self):
        with FakeLogin() as server:
            account = self.sign_in(server)
            address = login.request_practice(account, server.url, "127.0.0.1")
        self.assertEqual(address, ("127.0.0.1", 7777))
        path, headers, body = server.requests[-1]
        self.assertEqual(path, "/MultiplayerServer/RequestMultiplayerServer")
        self.assertEqual(body["SessionCookie"], "PvE")
        self.assertEqual(body["InitialPlayers"], ["title_player_account!E1"])
        self.assertNotIn(TICKET, repr(account))
        self.assertNotIn(ENTITY_TOKEN, repr(account))

    def test_other_game_servers_are_refused(self):
        with FakeLogin(host="10.0.0.1") as server:
            account = self.sign_in(server)
            with self.assertRaisesRegex(login.LoginError, "10.0.0.1"):
                login.request_practice(account, server.url)

    def test_sign_in_once_then_use_the_token(self):
        with FakeLogin() as server:
            with self.assertRaisesRegex(login.LoginError, "login command first"):
                login.log_in(self.file, server.url)
            self.assertEqual(server.requests, [])
            self.sign_in(server)
            saved = self.file.read_text()
            self.assertEqual({saved.strip()}, server.tokens)
            self.assertNotIn(PASSWORD, saved)
            self.assertNotIn(EMAIL, saved)
            with self.assertRaisesRegex(login.LoginError, "already"):
                login.remember(EMAIL, PASSWORD, self.file, server.url)
            self.assertEqual(self.file.read_text(), saved)
        self.assertEqual(len(server.requests), 3)

    def test_failed_sign_in_saves_nothing(self):
        with FakeLogin() as server:
            with self.assertRaises(login.LoginError) as caught:
                login.remember(EMAIL, "WRONG-PASSWORD", self.file, server.url)
            self.assertIn("InvalidEmailOrPassword", str(caught.exception))
            self.assertNotIn("WRONG-PASSWORD", str(caught.exception))
            self.assertEqual(len(server.requests), 1)  # no retry
            failure = 400, {"error": "AccountAlreadyLinked", "errorMessage": ""}
            server.override["/Client/LinkCustomID"] = failure
            with self.assertRaisesRegex(login.LoginError, "AccountAlreadyLinked"):
                login.remember(EMAIL, PASSWORD, self.file, server.url)
        self.assertFalse(self.file.exists())

    def test_accounts_are_never_created(self):
        self.file.parent.mkdir()
        self.file.write_text("UNKNOWN-TOKEN")
        with FakeLogin() as server:
            with self.assertRaisesRegex(login.LoginError, "AccountNotFound") as caught:
                login.log_in(self.file, server.url)
        self.assertNotIn("UNKNOWN-TOKEN", str(caught.exception))
        ((_, _, body),) = server.requests
        self.assertIs(body["CreateAccount"], False)

    def test_bad_answers(self):
        path = "/Client/LoginWithCustomID"
        self.file.parent.mkdir()
        self.file.write_text("TOKEN")
        for answer in ((200, {}), (200, []), (200, {"data": {}}), (500, []), (302, {})):
            with self.subTest(answer), FakeLogin() as server:
                server.override[path] = answer
                with self.assertRaises(login.LoginError):
                    login.log_in(self.file, server.url)
                self.assertEqual(len(server.requests), 1)

    def command(self, name, *flags, typed=None):
        """Run a command; typed is an email and password entered in a terminal."""
        output = io.StringIO()
        arguments = ["brawlin", name, "--account", str(self.file), *flags]
        stdout = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        stdin = mock.Mock(**{"isatty.return_value": typed is not None})
        email, password = typed or ("", "")
        with (
            mock.patch("sys.argv", arguments),
            mock.patch("sys.stdin", stdin),
            mock.patch("builtins.input", return_value=email),
            mock.patch("getpass.getpass", return_value=password),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(output),
        ):
            code = __main__.main()
        stdout.seek(0)
        return code, stdout.read() + output.getvalue()

    def test_several_games_and_their_stats(self):
        catalog.save(list(CATALOG.values()), self.folder)
        cards = "--cards", str(self.folder / "cards.json")
        logs = "--logs", str(self.folder / "logs")
        games = [FakeGame(rounds=2, session=TICKET) for _ in range(2)]
        account = login.Account(TICKET, ENTITY_TOKEN, "E1")
        with (
            FakeServer(TICKET, game=games[0]) as a,
            FakeServer(TICKET, game=games[1]) as b,
        ):
            places = iter([("127.0.0.1", a.port), ("127.0.0.1", b.port)])
            with (
                mock.patch.object(login, "log_in", return_value=account) as log_in,
                mock.patch.object(login, "request_practice", lambda _: next(places)),
                mock.patch.multiple(__main__, PACE=0.0, PAUSE=0.0),
                mock.patch.object(harness.run, "__defaults__", (0.0, lambda _: None)),
            ):
                flags = "--games", "2", "--label", "first try"
                code, output = self.command("play", *cards, *logs, *flags)
        self.assertEqual((code, log_in.call_count), (0, 2), output)
        self.assertIn("2 of 2 games finished", output)
        for path in (self.folder / "logs").glob("*.jsonl"):
            start = next(journal.read(path))
            self.assertEqual(start["strategy"], "shop")
            self.assertEqual(start["strategy_version"], harness.version())
        code, output = self.output_of_stats(*cards, *logs)
        self.assertEqual(code, 0)
        self.assertIn(f"shop {harness.version()} (first try)", output)
        self.assertIn("2 finished, 0 not finished", output)
        self.assertIn("4.0 on average", output)

    def output_of_stats(self, *flags):
        stdout = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        with (
            mock.patch("sys.argv", ["brawlin", "stats", *flags]),
            contextlib.redirect_stdout(stdout),
        ):
            code = __main__.main()
        stdout.seek(0)
        return code, stdout.read()

    def test_the_login_and_play_commands(self):
        catalog.save(list(CATALOG.values()), self.folder)
        flags = (
            "--cards", str(self.folder / "cards.json"),
            "--logs", str(self.folder / "logs"),
        )  # fmt: skip
        game = FakeGame(rounds=2, session=TICKET)
        with FakeServer(TICKET, game=game) as server, FakeLogin(port=server.port) as web:
            real_request = login.request_practice
            with (
                mock.patch.object(login.remember, "__defaults__", (web.url,)),
                mock.patch.object(login.log_in, "__defaults__", (web.url,)),
                mock.patch.object(
                    login, "request_practice",
                    lambda a: real_request(a, web.url, "127.0.0.1"),
                ),
                mock.patch.multiple(__main__, PACE=0.0, PAUSE=0.0),
            ):  # fmt: skip
                code, output = self.command("play", *flags)
                self.assertEqual(code, 1)
                self.assertIn("login command first", output)
                code, output = self.command("login")  # not in a terminal
                self.assertEqual(code, 1)
                self.assertEqual(web.requests, [])
                code, output = self.command("login", typed=(EMAIL, PASSWORD))
                self.assertEqual(code, 0, output)
                self.assertNotIn(PASSWORD, output)
                code, output = self.command("play", *flags)
        self.assertEqual((code, game.illegal), (0, []), output)
        self.assertIn("Finished in place 4", output)
        self.assertNotIn(TICKET, output)
        (log,) = (self.folder / "logs").glob("*.jsonl")
        written = log.read_text(encoding="utf-8")
        for secret in (TICKET, ENTITY_TOKEN, self.file.read_text().strip()):
            self.assertNotIn(secret, written)
        self.assertEqual(list(journal.read(log))[-1]["placement"], 4)


class LimitsTest(unittest.TestCase):
    def run_bot(self, game, **options):
        timing = {"settle": 0.03, "answer_timeout": 0.5, "phase_timeout": 2.0}
        with FakeServer("t", game=game) as server:
            with GameClient("127.0.0.1", server.port, "t") as client:
                bot = RandomBot(client, CATALOG, random.Random(1), **timing, **options)
                try:
                    bot.play()
                finally:
                    self.server = server

    def test_leaves_when_another_person_is_there(self):
        game = FakeGame()
        start = game.start

        def with_people():
            people = [game.player(), game.player().replace(text("me"), text("yo"))]
            info, ready, heroes = start()
            return [info, *(action(2, p) for p in people), ready, heroes]

        game.start = with_people
        with self.assertRaises(NotPractice):
            self.run_bot(game)
        self.assertEqual(self.server.commands, [])
        self.assertTrue(self.server.disconnected)

    def test_plays_with_people_only_when_told_to(self):
        self.run_bot(FakeGame(rounds=2), people=True)
        game = FakeGame(rounds=2)
        game.player_again = game.start

        def with_people():
            person = game.player().replace(text("me"), text("yo"))
            info, ready, heroes = game.player_again()
            return [info, action(2, game.player()), action(2, person), ready, heroes]

        game.start = with_people
        self.run_bot(game, people=True)
        self.assertTrue(game.finished)
        self.assertEqual(game.illegal, [])

    def test_the_command_line_leaves_people_alone_by_default(self):
        cases = {(): (3.0, False), ("--people",): (3.0, True), ("--pace", "1"): (1.0, False)}
        for flags, (pace, people) in cases.items():
            seen = self.options(*flags)
            self.assertEqual((seen["pace"], seen["people"]), (pace, people))
            self.assertEqual(seen["pause"], 2.0)

    def test_the_command_line_refuses_to_hurry_or_to_go_on_with_people(self):
        for flags in (("--pace", "0.5"), ("--people", "--games", "2"), ("--pace", "nan")):
            self.assertIsNone(self.options(*flags), flags)

    def options(self, *flags):
        """What the bot is told to do, or None if there is no game."""
        with tempfile.TemporaryDirectory() as folder:
            catalog.save(list(CATALOG.values()), folder)
            arguments = [
                "brawlin", "play", "--strategy", "random", *flags,
                "--cards", str(Path(folder) / "cards.json"), "--logs", folder,
            ]  # fmt: skip
            bot = mock.Mock(strategy="random", files=())
            bot.return_value.play.return_value = 4
            out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
            with (
                mock.patch("sys.argv", arguments),
                mock.patch.dict(__main__.BOTS, random=bot),
                mock.patch.object(login, "log_in") as log_in,
                mock.patch.object(login, "request_practice", return_value=("x", 1)),
                mock.patch.object(__main__, "GameClient", mock.MagicMock()),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                code = __main__.main()
            if code:
                log_in.assert_not_called()
                return None
            return bot.call_args.kwargs

    def test_moves_keep_their_distance(self):
        game, times = FakeGame(rounds=1), []
        command = game.command

        def timed(message):
            if message.name not in ("ConfirmChoice", "Concede"):
                times.append(time.perf_counter())
            return command(message)

        game.command = timed
        self.run_bot(game, pace=0.2)
        gaps = [b - a for a, b in zip(times, times[1:])]
        self.assertTrue(gaps)
        self.assertGreater(min(gaps), 0.15)
