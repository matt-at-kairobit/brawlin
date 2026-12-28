"""Joining a private game, against a stand-in on this computer."""

import contextlib
import io
import logging
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from brawlin import __main__, catalog, group, journal, login
from brawlin.group import PLAYING
from tests.fake_game import CATALOG, FakeGame, text
from tests.fake_server import FakeServer, action
from tests.test_login import ENTITY_TOKEN, TICKET, FakeLogin

NAME = "our game"
ME = "E1"
FUNCTION = "/CloudScript/ExecuteFunction"
LOOK, MEMBERS = "/Object/GetObjects", "/Group/ListGroupMembers"
ADD, REMOVE = "/Group/AddMembers", "/Group/RemoveMembers"
ACCOUNT = login.Account(TICKET, ENTITY_TOKEN, ME)


class FakeLobby(FakeLogin):
    """A group that somebody else made; the host starts after some looks."""

    def __init__(self, start_after=2, old=None, **where):
        super().__init__(**where)
        self.start_after, self.looks = start_after, 0
        self.address = old  # what the group's data holds
        self.inside, self.playing = [], {"HOST"}
        self.failing = {}  # path -> how many times still

    def answer(self, path, headers, body):
        if path in self.override:
            return self.override[path]
        if self.failing.get(path):
            self.failing[path] -= 1
            return 500, {"error": "Busy", "errorMessage": "later"}
        ours = FUNCTION, LOOK, MEMBERS, ADD, REMOVE
        if path not in ours:
            return super().answer(path, headers, body)
        if headers.get("X-EntityToken") != ENTITY_TOKEN:
            return 401, {"error": "NotAuthenticated", "errorMessage": "no"}
        return 200, {"data": self.act(path, body)}

    def act(self, path, body):
        entity = {"Id": "G1", "Type": "group"}
        if path == FUNCTION:
            values = body["FunctionParameter"]
            if body["FunctionName"] == "LeaveGroup":
                assert values == {"groupId": "G1"}
                self.inside.remove(ME)
                return {"FunctionResult": {}}
            assert body["FunctionName"] == "JoinGroup"
            if values["groupName"] != NAME:
                return {"FunctionResult": None, "Error": {"Error": "NotFound"}}
            self.inside.append(ME)
            return {"FunctionResult": {"data": {"Group": entity, "GroupName": NAME}}}
        if path == LOOK:
            assert body["Entity"] == entity
            self.looks += 1
            if self.looks > self.start_after:
                self.address = self.host, self.game_port
            held = {"hostId": "HOST"}
            if self.address:
                held |= {"serverIp": self.address[0], "serverPort": self.address[1]}
            return {
                "Objects": {
                    key: {"ObjectName": key, "EscapedDataObject": f'"{value}"'}
                    for key, value in held.items()
                }
            }
        assert body["Group"] == entity
        if path == MEMBERS:
            keys = [{"Key": {"Id": one}} for one in sorted(self.playing)]
            return {
                "Members": [
                    {"RoleId": "r1", "RoleName": "Bot", "Members": [{"Key": {"Id": ME}}]},
                    {"RoleId": PLAYING, "RoleName": "Members", "Members": keys},
                ]
            }
        assert body["RoleId"] == PLAYING
        assert body["Members"] == [{"Id": ME, "Type": "title_player_account"}]
        (self.playing.add if path == ADD else self.playing.remove)(ME)
        return {}

    def asked(self, path):
        return [body for where, _, body in self.requests if where == path]


class GroupTest(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)

    def wait(self, server, **options):
        options = {"game_server": "127.0.0.1", "pause": lambda _: None} | options
        with group.joined(ACCOUNT, NAME, "Bot", server.url) as lobby:
            return group.wait(lobby, **options)

    def test_joins_waits_and_leaves(self):
        pauses = []
        with FakeLobby(port=1234) as server:
            found = self.wait(server, pause=pauses.append)
        self.assertEqual(found, ("127.0.0.1", 1234))
        self.assertEqual(pauses, [5.0, 5.0])
        self.assertIn(ME, server.playing)
        self.assertEqual(server.inside, [])
        join, leave = server.asked(FUNCTION)
        self.assertEqual(
            join["FunctionParameter"], {"displayName": "Bot", "groupName": NAME}
        )
        self.assertEqual(server.requests[-1][2], leave)
        # A guest never asks for a server or writes the group's data.
        paths = {path for path, _, _ in server.requests}
        self.assertEqual(paths, {FUNCTION, LOOK, MEMBERS, ADD})

    def test_the_answer_may_have_another_wrapping(self):
        inside = {"Group": {"Id": "G1", "Type": "group"}}
        for answer in (inside, {"a": 1, "b": {"group": {"id": "G1"}}}):
            self.assertEqual(group._group_id(answer), "G1")
        for answer in (None, [], "G1", {}, {"Group": "G1"}, {"Group": {"Id": 3}}):
            self.assertIsNone(group._group_id(answer))

    def test_an_unknown_name(self):
        with FakeLobby() as server:
            with self.assertRaisesRegex(login.LoginError, "is the name right"):
                group.join(ACCOUNT, "other", "Bot", server.url)
            strange = {"FunctionResult": {"x": {"y": "secret"}}}
            server.override[FUNCTION] = 200, {"data": strange}
            with self.assertRaisesRegex(login.LoginError, r"only x \(y\)$"):
                group.join(ACCOUNT, NAME, "Bot", server.url)
        self.assertEqual(len(server.requests), 2)  # never tried again

    def test_an_old_game_is_not_joined(self):
        with FakeLobby(start_after=1, old=("127.0.0.1", 99), port=1234) as server:
            self.assertEqual(self.wait(server)[1], 1234)
        logging.disable(logging.NOTSET)
        with FakeLobby(old=("127.0.0.1", 1234), port=1234) as server:
            with self.assertLogs(group.log, "WARNING") as said:
                with self.assertRaisesRegex(login.LoginError, "in time"):
                    self.wait(server, patience=0.0)
        self.assertIn("new group", said.output[0])
        self.assertEqual(server.inside, [])

    def test_gives_up_when_the_host_does_not_start(self):
        with FakeLobby(start_after=10**9) as server:
            with self.assertRaisesRegex(login.LoginError, "in time"):
                self.wait(server, patience=0.05)
        self.assertEqual(server.inside, [])

    def test_other_game_servers_are_refused(self):
        with FakeLobby(host="10.0.0.1") as server:
            with self.assertRaisesRegex(login.LoginError, "10.0.0.1"):
                self.wait(server, game_server=login.GAME_SERVER)
        self.assertEqual((server.inside, server.asked(ADD)), ([], []))

    def test_a_few_failed_looks_do_not_matter(self):
        for path in (LOOK, MEMBERS):
            with self.subTest(path), FakeLobby(start_after=4) as server:
                server.failing[path] = 2
                self.wait(server)
            with self.subTest(path), FakeLobby(start_after=9) as server:
                server.failing[path] = 99
                with self.assertRaisesRegex(login.LoginError, "Busy"):
                    self.wait(server)
                self.assertEqual(server.failing[path], 96)
                self.assertEqual(server.inside, [])

    def test_strange_data_stops_the_wait(self):
        held = {"serverPort": {"EscapedDataObject": '"many"'}}
        with FakeLobby() as server:
            server.override[LOOK] = 200, {"data": {"Objects": held}}
            with self.assertRaisesRegex(login.LoginError, "unexpected form"):
                self.wait(server)

    def test_is_ready_before_the_host_starts(self):
        with FakeLobby() as server:
            server.playing.add(ME)  # left over from a game that broke off
            self.wait(server)
        self.assertEqual(len(server.asked(REMOVE)), 1)

    def test_trouble_with_marks_or_leaving_does_not_hide_the_game(self):
        with FakeLobby() as server:
            server.failing[ADD] = 1
            with group.joined(ACCOUNT, NAME, "Bot", server.url) as lobby:
                group.wait(lobby, "127.0.0.1", pause=lambda _: None)
                server.failing[FUNCTION] = 1
        self.assertEqual(server.failing[FUNCTION], 0)
        with FakeLobby() as server, self.assertRaises(KeyboardInterrupt):
            with group.joined(ACCOUNT, NAME, "Bot", server.url):
                raise KeyboardInterrupt
        self.assertEqual(server.inside, [])


class PlayTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        catalog.save(list(CATALOG.values()), self.folder)

    def play(self, web, *flags):
        output = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        real_wait, real_joined = group.wait, group.joined
        arguments = [
            "brawlin", "play", *flags, "--cards", str(self.folder / "cards.json"),
            "--logs", str(self.folder / "logs"),
        ]  # fmt: skip
        with (
            mock.patch("sys.argv", arguments),
            mock.patch.object(login, "log_in", return_value=ACCOUNT) as log_in,
            mock.patch.object(login, "request_practice") as practice,
            mock.patch.object(
                group, "joined", lambda a, n, p: real_joined(a, n, p, web.url)
            ),
            mock.patch.object(
                group, "wait",
                lambda g: real_wait(g, "127.0.0.1", pause=lambda _: None),
            ),
            mock.patch.multiple(__main__, FASTEST=0.0, PAUSE=0.0),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
        ):  # fmt: skip
            code = __main__.main()
            practice.assert_not_called()
        output.seek(0)
        return code, output.read(), log_in

    def test_a_whole_private_game_with_a_person(self):
        game = FakeGame(rounds=2, session=TICKET)
        start = game.start

        def with_the_host():
            host = game.player().replace(text("me"), text("yo"))
            info, ready, heroes = start()
            return [info, action(2, game.player()), action(2, host), ready, heroes]

        game.start = with_the_host
        with (
            FakeServer(TICKET, game=game) as server,
            FakeLobby(port=server.port) as web,
        ):
            code, output, _ = self.play(web, "--group", f" {NAME} ", "--name", "Robot")
        self.assertEqual((code, game.illegal, game.finished), (0, [], True), output)
        self.assertIn("Waiting for the host", output)
        self.assertIn("Finished in place 4", output)
        self.assertEqual(web.inside, [])
        join, leave = web.asked(FUNCTION)
        self.assertEqual(join["FunctionParameter"]["displayName"], "Robot")
        self.assertEqual(leave["FunctionName"], "LeaveGroup")
        (log,) = (self.folder / "logs").glob("*.jsonl")
        written = log.read_text(encoding="utf-8") + output
        for secret in (TICKET, ENTITY_TOKEN):
            self.assertNotIn(secret, written)
        self.assertEqual(list(journal.read(log))[-1]["placement"], 4)

    def test_leaves_the_group_when_the_game_server_is_not_there(self):
        with FakeLobby(port=9) as web:
            code, output, _ = self.play(web, "--group", NAME)
        self.assertEqual((code, web.inside), (1, []), output)
        self.assertIn("Stopped:", output)

    def test_plays_with_people_at_one_move_a_second(self):
        bot = mock.Mock(strategy="random", files=())
        bot.return_value.play.return_value = 4
        lobby = mock.MagicMock()
        for flags, pace in (((), 1.0), (("--pace", "2"), 2.0)):
            with (
                mock.patch.dict(__main__.BOTS, random=bot),
                mock.patch.object(__main__, "GameClient", mock.MagicMock()),
                mock.patch.object(group, "joined", lobby),
                mock.patch.object(group, "wait", return_value=("x", 1)),
                mock.patch.object(login, "log_in"),
                mock.patch("sys.argv", [
                    "brawlin", "play", "--strategy", "random", "--group", NAME, *flags,
                    "--cards", str(self.folder / "cards.json"),
                    "--logs", str(self.folder / "logs"),
                ]),
                contextlib.redirect_stdout(
                    io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
                ),
            ):  # fmt: skip
                self.assertEqual(__main__.main(), 0)
            self.assertEqual(lobby.call_args.args[1:], (NAME, "Kairobit"))
            options = bot.call_args.kwargs
            self.assertEqual((options["pace"], options["people"]), (pace, True))

    def test_one_game_at_a_time_and_a_name(self):
        with FakeLobby() as web:
            for flags in (("--group", NAME, "--games", "2"), ("--group", " ")):
                code, _, log_in = self.play(web, *flags)
                self.assertEqual(code, 1)
                log_in.assert_not_called()
            self.assertEqual(web.requests, [])


if __name__ == "__main__":
    unittest.main()
