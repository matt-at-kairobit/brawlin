import random
import tempfile
import unittest
from pathlib import Path

from brawlin import journal, protocol, session
from brawlin.bot import RandomBot, Stuck
from brawlin.client import GameClient
from brawlin.gamelog import GameLog
from brawlin.journal import Journal
from tests.fake_game import CATALOG, FakeGame
from tests.fake_server import FakeServer, action

TOKEN = "TEST-TOKEN-not-a-real-one"


class JournalTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "logs"

    def play(self, game):
        timing = {"settle": 0.03, "answer_timeout": 0.5, "phase_timeout": 2.0}
        with FakeServer(TOKEN, game=game) as server:
            with Journal.create(self.folder, CATALOG) as log:
                with GameClient("127.0.0.1", server.port, TOKEN, journal=log) as client:
                    RandomBot(client, CATALOG, random.Random(1), **timing).play()
        return server

    def only_log(self):
        (path,) = self.folder.glob("*.jsonl")
        return path, list(journal.read(path))

    def test_a_whole_game(self):
        server = self.play(FakeGame(rounds=4, session=TOKEN))
        path, records = self.only_log()

        self.assertEqual(records[0]["type"], "start")
        self.assertEqual(records[0]["version"], journal.VERSION)
        self.assertEqual(records[-1]["type"], "end")
        self.assertEqual(records[-1]["placement"], 4)
        self.assertEqual(records[-1]["round"], 4)
        self.assertIsNone(records[-1]["error"])
        times = [r["t"] for r in records]
        self.assertEqual(times, sorted(times))

        sent = [r["name"] for r in records if r["type"] == "sent"]
        self.assertEqual(sent, [m.name for m in server.commands])
        self.assertTrue([r for r in records if r["type"] == "move"])
        moments = [r["moment"] for r in records if r["type"] == "state"]
        self.assertEqual(moments, ["turn start", "turn end"] * 4 + ["game over"])

        # Offline, the raw messages give back every recorded state.
        rebuilt = [
            (record["state"], journal.plain(journal.snapshot(state), CATALOG))
            for record, state in journal.replay(path)
        ]
        self.assertEqual(len(rebuilt), 9)
        for recorded, state in rebuilt:
            self.assertEqual(recorded, state)
        first = rebuilt[0][0]
        self.assertEqual(first["phase"], "shop")
        self.assertIn(first["shop"]["0"]["card"], ("Pig", "Tree"))

        loaded = session.load(path)
        self.assertEqual(loaded.errors, [])
        lines = "\n".join(GameLog(loaded, CATALOG).lines())
        self.assertIn("> brawl", lines)

    def test_the_token_is_never_written(self):
        self.play(FakeGame(rounds=1, session=TOKEN))
        path, records = self.only_log()
        text = path.read_text(encoding="utf-8")
        self.assertNotIn(TOKEN, text)
        self.assertNotIn(TOKEN.encode().hex(), text)
        self.assertNotIn(TOKEN.encode("utf-16-le").hex(), text)
        info = next(r for r in records if r.get("name") == "ConnectionInfo")
        self.assertEqual(info["fields"]["session"], "*" * len(TOKEN))
        again = protocol.decode_named(bytes.fromhex(info["raw"]))[1]
        self.assertEqual(again.fields, info["fields"])

    def test_undecodable_messages_are_kept_raw(self):
        bad = action(99, TOKEN.encode("utf-16-le"))
        with FakeServer(TOKEN, script=[bad, action(17)]) as server:
            with Journal.create(self.folder) as log:
                with GameClient("127.0.0.1", server.port, TOKEN, journal=log) as game:
                    self.assertTrue(game.poll(2))
        path, records = self.only_log()
        (error,) = [r for r in records if r["type"] == "error"]
        self.assertIn("99", error["error"])
        stars = ("*" * len(TOKEN)).encode("utf-16-le").hex()
        self.assertTrue(error["raw"].endswith(stars))
        self.assertEqual(len(session.load(path).errors), 1)

    def test_a_failed_game_says_why(self):
        with self.assertRaises(Stuck):
            self.play(FakeGame(ignore=("Brawl",)))
        _, records = self.only_log()
        self.assertIsNone(records[-1]["placement"])
        self.assertRegex(records[-1]["error"], "Stuck: no answer to: end turn")
        self.assertTrue([r for r in records if r.get("ignored")])

    def test_a_log_cut_short_is_still_readable(self):
        self.play(FakeGame(rounds=2))
        path, records = self.only_log()
        path.write_bytes(path.read_bytes()[:-10])
        self.assertEqual(list(journal.read(path)), records[:-1])
        self.assertEqual(len(list(journal.replay(path))), 5)
        self.assertTrue(session.load(path).events)

    def test_lines_are_on_disk_at_once(self):
        with Journal.create(self.folder) as log:
            log.write("move", move="x")
            self.assertEqual(len(self.only_log()[1]), 2)

    def test_never_overwrites(self):
        path = self.folder / "game.jsonl"
        with Journal(path):
            pass
        before = path.read_bytes()
        with self.assertRaises(FileExistsError):
            Journal(path)
        self.assertEqual(path.read_bytes(), before)

    def test_without_a_path_nothing_is_written(self):
        with Journal() as log:
            log.write("move", move="x")
            log.received(b"not decoded either")
        self.assertFalse(self.folder.exists())
