"""Checks against real captures and recordings, which are never committed.

Captures go in captures/ (or BRAWLIN_CAPTURES). Recordings are read from the
folder the game writes them to (or BRAWLIN_RECORDINGS).
"""

import os
import struct
import time
import unittest
from collections import Counter
from pathlib import Path

from brawlin import enet, netcode, protocol, session
from brawlin.capture import read_datagrams
from brawlin.client import GameClient
from brawlin.enet import Receiver
from brawlin.gamelog import GameLog
from brawlin.protocol import NO_GUID, Zone
from brawlin.state import GameState, Phase
from brawlin.transport import Link, State
from tests.fake_server import FakeServer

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

    def test_state_knows_every_card_the_player_clicked(self):
        for path in self.each():
            state, clicks = GameState(), Counter()
            for event in session.load(path).events:
                message = event.message
                if event.from_server:
                    state.apply(message)
                    continue
                clicks[message.name] += 1
                if message.name in ("SelectChoice", "ConfirmChoice"):
                    self.assertIn(message["card"], [c.id for c in state.choice.cards])
                elif message.name in ("MoveCard", "CastSpell", "SellCard"):
                    card = state.cards[message["card"]]
                    self.assertIs(state.zone(card.zone)[card.slot], card)
                    self.assertTrue(card.movable)
                    if card.zone == Zone.SHOP:
                        self.assertLessEqual(card.cost, state.gold)
                    if message.fields.get("target", NO_GUID) != NO_GUID:
                        self.assertIn(message["target"], card.valid_targets)
                        self.assertIsNotNone(state.find(message["target"]))
                if message.name != "Concede":
                    phases = (Phase.SHOP, Phase.HERO)
                    self.assertIn(state.phase, phases, message.name)
            self.assertGreater(clicks["MoveCard"], 10)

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


@unittest.skipUnless(CAPTURES, "no captures available")
class ClientAgainstCaptureTest(unittest.TestCase):
    """Nothing here leaves this computer: the capture plays the server."""

    def test_answers_the_real_server_like_the_real_client(self):
        for path in CAPTURES:
            datagrams = list(read_datagrams(path))
            sent = [d for d in datagrams if not d.from_server]
            real = [c for d in sent for c in enet.parse_packet(d.payload)]
            # Line our clock up with the real client's 16-bit millisecond one.
            stamp = struct.unpack_from(">H", sent[0].payload, 2)[0]
            offset = (stamp + 0.5) / 1000 - sent[0].time
            connect_id = struct.unpack(">I", real[0].header[40:44])[0]
            link = Link(sent[0].time + offset, connect_id)
            ours = link.flush(sent[0].time + offset)
            self.assertEqual(ours, [sent[0].payload])
            repeats = set()
            for datagram in datagrams[1:]:
                now = datagram.time + offset
                if datagram.from_server:
                    link.receive(datagram.payload, now)
                else:
                    for command in enet.parse_packet(datagram.payload):
                        if command.kind == enet.RELIABLE:
                            if command.sequence not in repeats:
                                link.send(command.payload)
                            repeats.add(command.sequence)
                        elif command.kind == enet.UNSEQUENCED:
                            link.send_unsequenced(command.payload)
                out = link.flush(now)
                ours += out
                # Our pings fall at other moments than the real client's, so the
                # recorded server cannot answer them.
                for data in out:
                    for command in enet.parse_packet(data):
                        if command.kind == enet.PING:
                            echo = command.header[2:4] * 2 + data[2:4]
                            link.receive(b"\x10\0\1\xff" + echo, now)
            self.assertEqual(link.dropped, 0)
            self.assertIs(link.state, State.CONNECTED)
            mine = [c for data in ours for c in enet.parse_packet(data)]

            def acks(commands):
                return Counter(c.header for c in commands if c.kind == enet.ACK)

            seen = Counter(
                bytes([enet.ACK, c.channel]) + c.header[2:4] * 2 + d.payload[2:4]
                for d in datagrams
                if d.from_server
                for c in enet.parse_packet(d.payload)
                if c.header[0] & 0x80
            )
            self.assertEqual(acks(mine), seen)
            # The capture tool may miss packets, so compare what both saw.
            self.assertGreater(len(acks(real) & seen), 0.95 * len(seen))
            peers = [struct.unpack_from(">H", d)[0] & 0x3FFF for d in ours[1:]]
            real_peer = struct.unpack_from(">H", sent[1].payload)[0] & 0x3FFF
            self.assertEqual(set(peers), {real_peer})

    def test_builds_the_real_connection_request_and_snapshots(self):
        for path in CAPTURES:
            requests = snapshots = 0
            for datagram in read_datagrams(path):
                if datagram.from_server:
                    continue
                for command in enet.parse_packet(datagram.payload):
                    if command.kind not in (enet.RELIABLE, enet.UNSEQUENCED):
                        continue
                    ((kind, body),) = netcode.split_batch(command.payload)
                    if kind == netcode.CONNECTION_REQUEST:
                        requests += 1
                        token = body[12:].decode("ascii")
                        built = netcode.build_connection_request(token)
                    elif kind == netcode.SNAPSHOT:
                        snapshots += 1
                        built = netcode.build_snapshot(*struct.unpack_from("<iH", body))
                    else:
                        continue
                    self.assertTrue(built == command.payload)  # never print a token
            self.assertEqual(requests, 1)
            self.assertGreater(snapshots, 1000)

    def test_whole_game_through_a_bad_network(self):
        for path in CAPTURES:
            receiver, batches = enet.Receiver(), []
            for datagram in read_datagrams(path):
                if datagram.from_server:
                    batches += receiver.feed(datagram.payload)
            expected = [e.message for e in session.load(path).events if e.from_server]
            got = []
            with FakeServer("t", batches[1:], loss=0.2) as server:  # [0] is approval
                with GameClient("127.0.0.1", server.port, "t") as game:
                    deadline = time.perf_counter() + 45
                    while len(got) < len(expected) and time.perf_counter() < deadline:
                        got += game.poll(0.1)
                    self.assertEqual(game.errors, [])
            self.assertEqual(len(got), len(expected))
            self.assertTrue(got == expected)
            self.assertEqual(server.problems, [])


@unittest.skipUnless(RECORDINGS, "no recordings available")
class RecordingsTest(unittest.TestCase):
    def test_every_recording_decodes_and_prints(self):
        for path in RECORDINGS:
            with self.subTest(path.name):
                loaded = session.load(path)
                self.assertEqual(loaded.errors, [])
                for line in GameLog(loaded).lines():
                    self.assertNotRegex(line, "[0-9a-f]{40}")  # session ticket

    def test_state_stays_consistent_in_every_recording(self):
        checked = Counter()
        for path in RECORDINGS:
            with self.subTest(path.name):
                state = GameState()
                messages = [e.message for e in session.load(path).events]
                for message, after in zip(messages, [*messages[1:], None]):
                    name = message.name
                    if state.phase is Phase.SHOP and name == "MoveCard":
                        # Everything that moves is known, except spent spells.
                        known = message["card"] in state.cards
                        self.assertEqual(known, message["zone"] != Zone.SPELL)
                    if name == "EnterBrawlPhase":
                        # The server states our gold after a whole turn's
                        # spending. (Its health is already the one after combat.)
                        for field in (
                            "gold", "level", "experience", "next_level_experience",
                            "hero_id", "hero_template",
                        ):  # fmt: skip
                            said = getattr(message["first"], field)
                            self.assertEqual(said, getattr(state.player, field), field)
                    state.apply(message)
                    if name == "AddPlayer" and message["player"].id == state.me:
                        self.assertEqual(message["player"], state.player)
                        checked["player"] += 1
                    self.assertGreaterEqual(state.gold, 0)
                    if state.phase is not Phase.SHOP or not after:
                        continue
                    # Between actions, the server only lets us use what we can
                    # afford: an outside check on our gold and the card costs.
                    if after.name == "EnterBrawlPhase":
                        for card in state.shop.values():
                            if card.movable:
                                self.assertLessEqual(card.cost, state.gold)
                                checked["affordable"] += 1
                        spots = Counter((c.zone, c.slot) for c in state.cards.values())
                        self.assertEqual([s for s, n in spots.items() if n > 1], [])
                        self.assertIsNotNone(state.hero)
                        checked["table"] += 1
                if messages[-1].name == "EnterResultsPhase":
                    self.assertIs(state.phase, Phase.OVER)
        self.assertGreater(checked["player"], 0)
        self.assertGreater(checked["affordable"], 0)
        self.assertGreater(checked["table"], 0)
