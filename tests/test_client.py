import socket
import struct
import time
import unittest

from brawlin import enet, protocol
from brawlin.client import GameClient
from brawlin.protocol import Zone
from brawlin.transport import Link, State
from tests.fake_server import FakeServer, action

TOKEN = "TEST-TOKEN-not-a-real-one"
CARD = "00112233445566778899aabbccddeeff"
CONNECT_ID = 0x1568047C


def text(value):
    return struct.pack("<i", len(value)) + value.encode("utf-16-le")


def gold(change):
    return action(5, text("me") + struct.pack("<i", change))


def verify(connect_id=CONNECT_ID):
    body = struct.pack(
        ">HBBIIIIIIIII", 0x285, 1, 1, 1280, 65536, 1, 0, 0, 5000, 2, 2, connect_id
    )
    return struct.pack(">HHBBH", 0x5000, 7, 0x83, 0xFF, 1) + body


def from_server(frame, stamp=9):
    return struct.pack(">HH", 0x5000, stamp) + frame


def ack(channel, sequence, sent):
    return from_server(struct.pack(">BBHHH", 1, channel, sequence, sequence, sent))


def kinds(datagrams):
    return [c.kind for data in datagrams for c in enet.parse_packet(data)]


class LinkTest(unittest.TestCase):
    """Exact behaviour, with a made-up clock."""

    def connected(self):
        link = Link(0.0, CONNECT_ID)
        link.flush(0.0)
        link.receive(verify(), 0.1)
        self.assertIs(link.state, State.CONNECTED)
        self.assertEqual(kinds(link.flush(0.1)), [enet.ACK])
        return link

    def test_connect_matches_captured_bytes(self):
        (data,) = Link(20.342, CONNECT_ID).flush(20.342)
        self.assertEqual(
            data.hex(),
            "4fff4f7682ff00010000ffff00000500000100000000000100000000"
            "000000000000138800000002000000021568047c00000000",
        )

    def test_verify_for_another_connection_is_ignored(self):
        link = Link(0.0, CONNECT_ID)
        link.receive(verify(CONNECT_ID + 1), 0.1)
        self.assertIs(link.state, State.CONNECTING)
        self.assertEqual(link.dropped, 1)

    def test_resends_back_off_until_acknowledged(self):
        link = self.connected()
        link.send(b"hello")
        times = [t / 100 for t in range(10, 400) if link.flush(t / 100)]
        self.assertEqual(times, [0.1, 0.6, 1.6, 3.6])
        link.receive(ack(0, 1, 3600), 3.7)
        self.assertEqual(link.unacknowledged, 0)
        self.assertAlmostEqual(link.round_trip, 0.1, places=3)

    def test_gives_up_on_a_silent_server(self):
        link = self.connected()
        link.send(b"hello")
        t = 0.1
        while link.state is State.CONNECTED and t < 60:
            link.flush(t)
            t += 0.05
        self.assertEqual(link.reason, "timed out")
        self.assertTrue(5 < t <= 32, t)
        with self.assertRaises(ConnectionError):
            link.send(b"more")

    def test_pings_only_when_quiet(self):
        link = self.connected()
        self.assertEqual(link.flush(0.55), [])
        self.assertEqual(kinds(link.flush(0.65)), [enet.PING])
        self.assertEqual(link.flush(0.7), [])  # one at a time

    def test_reorders_and_acknowledges_repeats_again(self):
        link = self.connected()

        def message(sequence):
            frame = struct.pack(">BBHH", 0x86, 0, sequence, 1) + bytes([sequence])
            return from_server(frame)

        self.assertEqual(link.receive(message(2), 0.2), [])
        self.assertEqual(link.receive(message(1), 0.2), [b"\1", b"\2"])
        self.assertEqual(link.receive(message(1), 0.2), [])
        acks = [c.header for d in link.flush(0.2) for c in enet.parse_packet(d)]
        self.assertEqual([h[3] for h in acks], [2, 1, 1])
        self.assertEqual({h[6:] for h in acks}, {b"\0\x09"})

    def test_sequence_numbers_wrap(self):
        link = self.connected()
        link._sequence[0] = 0xFFFE
        for expected in (0xFFFF, 0, 1):
            link.send(b"x")
            (command,) = enet.parse_packet(link.flush(0.2)[0])
            self.assertEqual(command.sequence, expected)

    def test_garbage_and_wrong_sessions_are_dropped(self):
        link = self.connected()
        good = struct.pack(">BBHH", 0x86, 0, 1, 1) + b"x"
        for bad in (
            b"", b"\x50", b"\xff" * 40,  # junk
            from_server(good[:-1]),  # cut off
            b"\x60\0\0\0" + good,  # another session
        ):  # fmt: skip
            self.assertEqual(link.receive(bad, 0.2), [])
        self.assertEqual(link.dropped, 5)
        self.assertEqual(link.flush(0.2), [])
        self.assertEqual(link.receive(from_server(good), 0.2), [b"x"])

    def test_large_queues_are_split_into_datagrams(self):
        link = self.connected()
        for _ in range(100):
            link.send(bytes(60))
        datagrams = link.flush(0.2)
        self.assertEqual(len(kinds(datagrams)), 100)
        self.assertLessEqual(max(map(len, datagrams)), 1280)
        with self.assertRaises(ValueError):
            link.send(bytes(1300))


class ClientTest(unittest.TestCase):
    """The real client over real sockets, against the fake server."""

    def collect(self, game, count, seconds=10):
        messages, deadline = [], time.perf_counter() + seconds
        while len(messages) < count and time.perf_counter() < deadline:
            messages += game.poll(0.1)
        return messages

    def test_full_conversation(self):
        big = action(1, text("s") + text("b" * 3000) + text("ip") + text("db"))
        replies = {"Roll": [gold(-1), action(10)]}
        with FakeServer(TOKEN, [big, action(17)], replies) as server:
            with GameClient("127.0.0.1", server.port, TOKEN) as game:
                self.assertEqual(game.client_id, 1)
                first, second = self.collect(game, 2)
                self.assertEqual(len(first["build"]), 3000)  # arrived in fragments
                self.assertEqual(second.name, "EnterIntroPhase")
                game.send(protocol.roll())
                names = [m.name for m in self.collect(game, 2)]
                self.assertEqual(names, ["ModifyGold", "Roll"])
                game.send(protocol.move_card(CARD, Zone.CHARACTER, 3))
                game.send(protocol.concede())
                self.assertEqual(game.errors, [])
            time.sleep(0.05)
        self.assertEqual(
            [c.name for c in server.commands], ["Roll", "MoveCard", "Concede"]
        )
        self.assertEqual(server.commands[1]["slot"], 3)
        self.assertTrue(server.disconnected)
        self.assertEqual(server.problems, [])

    def test_bad_network_loses_nothing(self):
        script = [gold(n) for n in range(300)]
        for seed in (1, 2, 3):
            with self.subTest(seed=seed):
                server = FakeServer(TOKEN, script, loss=0.2, seed=seed)
                with server, GameClient("127.0.0.1", server.port, TOKEN) as game:
                    for slot in range(40):
                        game.send(protocol.move_card(CARD, Zone.HAND, slot))
                    got = [m["change"] for m in self.collect(game, 300, 30)]
                    self.assertEqual(got, list(range(300)))
                    game.close(wait=20)
                slots = [c["slot"] for c in server.commands]
                self.assertEqual(slots, list(range(40)))
                self.assertEqual(server.problems, [])

    def test_closing_waits_for_the_last_commands(self):
        with FakeServer(TOKEN) as server:
            game = GameClient("127.0.0.1", server.port, TOKEN)
            server.loss = 0.6
            for _ in range(5):
                game.send(protocol.roll())
            game.send(protocol.concede())
            game.close(wait=20)
            game.close()  # closing twice is harmless
        self.assertEqual(len(server.commands), 6)
        self.assertEqual(server.commands[-1].name, "Concede")

    def test_heartbeat_while_idle(self):
        with FakeServer(TOKEN) as server:
            with GameClient("127.0.0.1", server.port, TOKEN) as game:
                start = time.perf_counter()
                while time.perf_counter() - start < 2:
                    self.assertEqual(game.poll(0.1), [])
            due = (time.perf_counter() - start) * 30
        ticks, sequences = zip(*server.snapshots)
        self.assertEqual(list(sequences), list(range(len(sequences))))
        self.assertTrue(50 <= len(ticks) <= due + 1, (len(ticks), due))
        self.assertTrue(due - 5 <= ticks[-1] <= due + 1, (ticks[-1], due))
        self.assertTrue(2 <= server.pings <= 4, server.pings)
        self.assertEqual(server.problems, [])

    def test_wrong_token_is_refused_without_repeating_it(self):
        with FakeServer(TOKEN) as server:
            with self.assertRaises(ConnectionError) as caught:
                GameClient("127.0.0.1", server.port, "wrong-token")
        self.assertIn("closed by the server", str(caught.exception))
        self.assertNotIn("wrong-token", str(caught.exception))

    def test_messages_before_a_kick_are_still_delivered(self):
        with FakeServer(TOKEN, [gold(1)]) as server:
            with GameClient("127.0.0.1", server.port, TOKEN) as game:
                time.sleep(0.05)
                server.kick()
                time.sleep(0.05)
                self.assertEqual([m["change"] for m in game.poll(1)], [1])
                with self.assertRaisesRegex(ConnectionError, "code 7"):
                    game.poll(1)

    def test_unknown_messages_are_noted_and_skipped(self):
        with FakeServer(TOKEN, [action(99), gold(4)]) as server:
            with GameClient("127.0.0.1", server.port, TOKEN) as game:
                self.assertEqual(self.collect(game, 1)[0]["change"], 4)
                self.assertEqual(game.errors, ["unknown action type 99"])

    def test_no_server(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as unused:
            unused.bind(("127.0.0.1", 0))
            with self.assertRaises(TimeoutError):
                GameClient("127.0.0.1", unused.getsockname()[1], TOKEN, timeout=0.5)
