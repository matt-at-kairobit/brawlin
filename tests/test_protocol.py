import struct
import tempfile
import unittest
from pathlib import Path

from brawlin import enet, netcode, protocol, session
from brawlin.gamelog import GameLog
from brawlin.protocol import Zone

CARD = "00112233445566778899aabbccddeeff"


def decode(batch):
    ((kind, body),) = netcode.split_batch(batch)
    assert kind == netcode.NAMED_MESSAGE
    return protocol.decode_named(body)


def action(kind, payload):
    body = struct.pack("<HQ", kind, 0) + payload
    return netcode.build_named(protocol.ACTION_RPC, body)


def text(value):
    return struct.pack("<i", len(value)) + value.encode("utf-16-le")


def reliable(sequence, payload):
    header = struct.pack(">HBBHH", 0x0001, 0x86, 0, sequence, len(payload))
    return header + payload


class NetcodeTest(unittest.TestCase):
    def test_xxhash32_reference_values(self):
        self.assertEqual(netcode.xxhash32(b""), 0x02CC5D05)
        self.assertEqual(netcode.xxhash32(b"Roll"), 0x4CFF584B)

    def test_packed_ints_round_trip(self):
        for value in (0, 6, 63, 64, 248, 16383, 16384, 1 << 29):
            packed = netcode.pack_uint(value)
            self.assertEqual(netcode.unpack_uint(packed, 0), (value, len(packed)))


class ClientMessageTest(unittest.TestCase):
    def test_constant_messages_match_captured_bytes(self):
        known = {
            protocol.brawl(): "0100184066f8a714",
            protocol.roll(): "010018404b58ff4c",
            protocol.concede(): "01001840ca50e986",
        }
        for built, prefix in known.items():
            self.assertEqual(built, bytes.fromhex(prefix) + bytes(12))
        self.assertEqual(
            protocol.lock(True), bytes.fromhex("0100184467ea2d76") + bytes(12) + b"\1"
        )

    def test_connection_messages_match_captured_layout(self):
        self.assertEqual(
            netcode.build_connection_request("ABCD").hex(),
            "01000c40" "5fe07c618a2f59d2" "04000000" "41424344",
        )
        self.assertEqual(
            netcode.build_snapshot(0x2BFA, 0x2BDF).hex(),
            "01003048" "fa2b0000" "df2b" + "00" * 12,
        )

    def test_targeted_messages_round_trip(self):
        server, message = decode(protocol.move_card(CARD, Zone.CHARACTER, 3))
        self.assertFalse(server)
        self.assertEqual(
            message.fields, {"card": CARD, "zone": Zone.CHARACTER, "slot": 3}
        )
        self.assertEqual(decode(protocol.sell_card(CARD))[1]["card"], CARD)
        self.assertEqual(
            decode(protocol.cast_spell(CARD))[1]["target"], protocol.NO_GUID
        )


class ServerActionTest(unittest.TestCase):
    def test_an_emote_comes_outside_the_queue(self):
        """As captured in a game against people, with another player id."""
        words = "AB" * 16, "EMOTE_HAPPY"
        body = bytes.fromhex("3b7e1fa300000000") + struct.pack("<HQ", 25, 0)
        for word in words:
            body += struct.pack("<i", len(word)) + word.encode("utf-16-le")
        said, message = protocol.decode_named(body)
        self.assertTrue(said)
        self.assertEqual(message.name, "Emote")
        self.assertEqual(tuple(message.fields.values()), words)
        with self.assertRaises(protocol.ProtocolError):
            protocol.decode_named(body + b"\0")

    def test_modify_gold(self):
        payload = text("bot-1") + struct.pack("<i", -2)
        server, message = decode(action(5, payload))
        self.assertTrue(server)
        self.assertEqual(message.fields, {"player": "bot-1", "change": -2})

    def test_leftover_and_missing_bytes_are_errors(self):
        payload = text("bot-1") + struct.pack("<i", -2)
        for bad in (payload + b"\0", payload[:-1]):
            with self.assertRaises(protocol.ProtocolError):
                decode(action(5, bad))

    def test_unknown_action_is_an_error(self):
        with self.assertRaises(protocol.ProtocolError):
            decode(action(99, b""))


class RecordingTest(unittest.TestCase):
    HEADER = b"ClientVersion:[0.0]|TransportVersion:[0]\n"

    def load(self, actions):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "record_x.txt"
            path.write_bytes(self.HEADER + actions)
            return session.load(path)

    @staticmethod
    def raw(kind, payload):
        return struct.pack("<HQ", kind, 0) + payload

    def test_reads_actions_back_to_back(self):
        loaded = self.load(
            self.raw(25, text("bot-1") + text("EMOTE_HAPPY"))
            + self.raw(34, text("Play_X"))
            + self.raw(10, b"")
        )
        self.assertTrue(loaded.is_recording)
        self.assertEqual(loaded.errors, [])
        self.assertEqual(
            [event.message.name for event in loaded.events],
            ["Emote", "PlayVO", "Roll"],
        )
        self.assertEqual(loaded.events[0].message["emote"], "EMOTE_HAPPY")
        self.assertIsNone(loaded.events[0].time)

    def test_stops_with_an_error_at_unknown_or_cut_off_actions(self):
        good = self.raw(10, b"")
        for rest in (self.raw(99, b"") + good, good[:4]):
            loaded = self.load(good + rest)
            self.assertEqual(len(loaded.events), 1)
            self.assertEqual(len(loaded.errors), 1)

    def test_empty_recording_prints_nothing(self):
        self.assertEqual(list(GameLog(self.load(b"")).lines()), [])


class EnetTest(unittest.TestCase):
    def test_reorders_and_drops_resends(self):
        receiver = enet.Receiver()
        got = []
        for sequence, body in ((1, b"a"), (3, b"c"), (3, b"c"), (2, b"b"), (1, b"a")):
            got += receiver.feed(reliable(sequence, body))
        self.assertEqual(got, [b"a", b"b", b"c"])
        self.assertEqual((receiver.duplicates, receiver.missing), (2, 0))

    def test_gap_is_reported(self):
        receiver = enet.Receiver()
        self.assertEqual(list(receiver.feed(reliable(2, b"b"))), [])
        self.assertEqual(receiver.missing, 1)

    def test_joins_fragments(self):
        receiver, got = enet.Receiver(), []
        for number, part in enumerate((b"abc", b"de")):
            header = struct.pack(
                ">HBBHHHIIII", 1, 0x88, 0, 1 + number, 1, len(part), 2, number, 5, number * 3
            )  # fmt: skip
            got += receiver.feed(header + part)
        self.assertEqual(got, [b"abcde"])


if __name__ == "__main__":
    unittest.main()
