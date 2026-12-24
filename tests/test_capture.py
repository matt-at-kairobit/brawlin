"""Checks against real captures, which are never committed.

Put them in captures/ or point BRAWLIN_CAPTURES at a folder.
"""

import os
import unittest
from pathlib import Path

from brawlin import netcode, protocol, session
from brawlin.capture import read_datagrams
from brawlin.enet import Receiver

ROOT = Path(__file__).parent.parent
FOLDER = Path(os.environ.get("BRAWLIN_CAPTURES", ROOT / "captures"))
CAPTURES = sorted(FOLDER.glob("*.pcapng"))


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
