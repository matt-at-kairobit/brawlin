"""Checks against real captures and recordings, which are never committed.

Captures go in captures/ (or BRAWLIN_CAPTURES). Recordings are read from the
folder the game writes them to (or BRAWLIN_RECORDINGS).
"""

import os
import unittest
from pathlib import Path

from brawlin import netcode, protocol, session
from brawlin.capture import read_datagrams
from brawlin.enet import Receiver
from brawlin.gamelog import GameLog

ROOT = Path(__file__).parent.parent
FOLDER = Path(os.environ.get("BRAWLIN_CAPTURES", ROOT / "captures"))
CAPTURES = sorted(FOLDER.glob("*.pcapng"))
GAME_FOLDER = Path.home() / "AppData/LocalLow/Good Luck Games/Storybook Brawl"
RECORDINGS = sorted(
    Path(os.environ.get("BRAWLIN_RECORDINGS", GAME_FOLDER)).glob("record_*.txt")
)


def rebuild(message):
    f = message.fields
    match message.name:
        case "MoveCard":
            return protocol.move_card(f["card"], f["zone"], f["slot"])
        case "CastSpell":
            return protocol.cast_spell(f["card"], f["target"])
        case "SellCard":
            return protocol.sell_card(f["card"])
        case "Lock":
            return protocol.lock(f["locked"])
        case "SelectChoice":
            return protocol.select_choice(f["card"])
        case "ConfirmChoice":
            return protocol.confirm_choice(f["card"])
        case name:
            return getattr(protocol, name.lower())()


@unittest.skipUnless(CAPTURES, "no captures available")
class CaptureTest(unittest.TestCase):
    def each(self):
        for path in CAPTURES:
            with self.subTest(path.name):
                yield path

    def test_everything_decodes(self):
        for path in self.each():
            decoded = session.load(path)
            self.assertEqual((decoded.errors, decoded.missing), ([], 0))
            self.assertTrue(decoded.events)

    def test_builders_reproduce_client_bytes(self):
        for path in self.each():
            receiver = Receiver()
            for datagram in read_datagrams(path):
                if datagram.from_server:
                    continue
                for batch in receiver.feed(datagram.payload):
                    for kind, body in netcode.split_batch(batch):
                        if kind == netcode.NAMED_MESSAGE:
                            message = protocol.decode_named(body)[1]
                            self.assertEqual(rebuild(message), batch, message.name)

    def test_actions_derived_from_the_server_match_the_clicks(self):
        """Drop the client's half, work it out again, and compare."""

        def actions(loaded):
            lines = (line[9:] for line in GameLog(loaded).lines())
            # The server never confirms these, or not in the same words.
            skip = ("> select", "> confirm", "> take", "> brawl", "> concede")
            return [
                line.partition(" to hand slot")[0]  # the server picks the slot
                for line in lines
                if line.startswith(">") and not line.startswith(skip)
            ]

        for path in self.each():
            loaded = session.load(path)
            server = [e for e in loaded.events if e.from_server]
            recording = session.Session(server, is_recording=True)
            self.assertTrue(actions(loaded))
            self.assertEqual(actions(recording), actions(loaded))

    def test_gold_ledger_balances(self):
        """Gold changes match card costs and never overdraw."""
        for path in self.each():
            gold, cards, command = 0, {}, None
            for event in session.load(path).events:
                m = event.message
                if not event.from_server:
                    command = m
                elif m.name == "EnterShopPhase":
                    gold, me, command = m["player"].gold, m["player"].id, None
                elif m.name == "ModifyGold" and m["player"] == me:
                    gold += m["change"]
                    self.assertGreaterEqual(gold, 0)
                    if command and command.name in ("MoveCard", "CastSpell"):
                        self.assertEqual(-m["change"], cards[command["card"]].cost)
                    elif command and command.name == "Roll":
                        self.assertEqual(m["change"], -1)
                    command = None
                elif m.name in ("CreateCard", "UpdateCard"):
                    cards[m["card"].id] = m["card"]


@unittest.skipUnless(RECORDINGS, "no recordings available")
class RecordingsTest(unittest.TestCase):
    def test_every_recording_decodes_and_prints(self):
        for path in RECORDINGS:
            with self.subTest(path.name):
                loaded = session.load(path)
                self.assertEqual(loaded.errors, [])
                for line in GameLog(loaded).lines():
                    self.assertNotRegex(line, "[0-9a-f]{40}")  # session ticket
