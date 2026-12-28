"""Checks against real captures and recordings, which are never committed.

Captures go in captures/ (or BRAWLIN_CAPTURES). Recordings are read from the
folder the game writes them to (or BRAWLIN_RECORDINGS).
"""

import os
import struct
import time
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from brawlin import catalog, enet, journal, netcode, protocol, session
from brawlin.capture import read_datagrams
from brawlin.client import GameClient
from brawlin.enet import Receiver
from brawlin.gamelog import GameLog
from brawlin.moves import legal_moves
from brawlin.protocol import NO_GUID, Zone
from brawlin.state import GameState, Phase
from brawlin.transport import Link, State
from tests.fake_server import FakeServer

ROOT = Path(__file__).parent.parent
FOLDER = Path(os.environ.get("BRAWLIN_CAPTURES", ROOT / "captures"))
EMPTY = 1000  # bytes: Wireshark was started, but there was no game
CAPTURES = [p for p in sorted(FOLDER.glob("*.pcapng")) if p.stat().st_size > EMPTY]
GAME_FOLDER = Path.home() / "AppData/LocalLow/Good Luck Games/Storybook Brawl"
RECORDINGS = sorted(
    Path(os.environ.get("BRAWLIN_RECORDINGS", GAME_FOLDER)).glob("record_*.txt")
)


CATALOG = ROOT / "data" / "cards.json"


def least(path, count):
    """How much a capture must hold, so that a check cannot pass on nothing.

    Only a game that was given up before its first fight may hold less.
    """
    names = {event.message.name for event in session.load(path).events}
    return count if "EnterBrawlPhase" in names or "Concede" not in names else 0


def connections(path):
    """A capture's datagrams, split into one list per match."""
    matches, current = [], None
    for datagram in read_datagrams(path):
        first = next(enet.parse_packet(datagram.payload), None)
        if first and first.kind == enet.CONNECT and first.header[40:44] != current:
            current = first.header[40:44]
            matches.append([])
        if matches:
            matches[-1].append(datagram)
    return matches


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
            if f["skip"]:
                return protocol.skip_choice()
            return protocol.confirm_choice(f["card"], f["replaced"])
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
            sent = [
                (receiver, datagram)
                for match in connections(path)
                for receiver in [Receiver()]
                for datagram in match
                if not datagram.from_server
            ]
            for receiver, datagram in sent:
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
            skip = ("> select", "> confirm", "> take", "> brawl", "> concede", "> skip")
            return [
                line.partition(" to hand slot")[0]  # the server picks the slot
                for line in lines
                if line.startswith(">")
                and not line.startswith(skip)
                and not line.endswith("(put back)")
            ]

        for path in self.each():
            loaded = session.load(path)
            server = [e for e in loaded.events if e.from_server]
            recording = session.Session(server, is_recording=True)
            self.assertGreaterEqual(len(actions(loaded)), least(path, 1))
            derived, clicked = actions(recording), actions(loaded)
            self.assertEqual(len(derived), len(clicked))
            for found, real in zip(derived, clicked, strict=True):
                # With no room, a card dropped on the board goes through the hand.
                self.assertIn(found, (real, real.partition(" to character slot")[0]))

    def test_state_knows_every_card_the_player_clicked(self):
        for path in self.each():
            state, clicks = GameState(), Counter()
            for event in session.load(path).events:
                message = event.message
                if event.from_server:
                    state.apply(message)
                    continue
                clicks[message.name] += 1
                if message.fields.get("skip"):
                    self.assertTrue(state.choice.can_skip)
                elif message.name in ("SelectChoice", "ConfirmChoice"):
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
                if message.fields.get("replaced", NO_GUID) != NO_GUID:
                    olds = [c.id for c in state.choice.replaceable]
                    self.assertIn(message["replaced"], olds)
                if message.name != "Concede":
                    phases = (Phase.SHOP, Phase.HERO)
                    self.assertIn(state.phase, phases, message.name)
            self.assertGreaterEqual(clicks["MoveCard"], least(path, 11))

    @unittest.skipUnless(CATALOG.exists(), "no card catalog extracted")
    def test_every_real_move_is_on_the_legal_list(self):
        cards = catalog.load(CATALOG)
        for path in self.each():
            state, checked = GameState(), 0
            events = session.load(path).events
            for index, event in enumerate(events):
                message = event.message
                if event.from_server:
                    state.apply(message)
                    continue
                if message.name == "Concede":
                    continue
                if message.name == "MoveCard":
                    card = state.cards[message["card"]]
                    answer = next(
                        e.message for e in events[index + 1 :]
                        if e.from_server and e.message.name == "MoveCard"
                    )  # fmt: skip
                    if (card.zone, card.slot) == (answer["zone"], answer["slot"]):
                        continue  # put back: pointless or refused
                legal = {c for m in legal_moves(state, cards) for c in m.commands}
                self.assertIn(rebuild(message), legal, message)
                checked += 1
            self.assertGreaterEqual(checked, least(path, 26))  # one stops in round 6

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
class JournalAgainstCaptureTest(unittest.TestCase):
    def test_real_games_replay_from_the_log_without_the_token(self):
        for path in CAPTURES:
            with self.subTest(path.name), tempfile.TemporaryDirectory() as folder:
                log = Path(folder) / "game.jsonl"
                state, applied, tokens = GameState(), 0, set()
                with journal.Journal(log) as writer:
                    for from_server, body in self.bodies(path):
                        if not from_server:
                            writer.sent(body)
                            continue
                        writer.received(body)
                        message = protocol.decode_named(body)[1]
                        if message.name == "ConnectionInfo":
                            tokens.add(message["session"])
                        state.apply(message)
                        applied += 1
                        if message.name in ("EnterBrawlPhase", "EnterResultsPhase"):
                            writer.state(state, "test", applied)
                written = log.read_bytes()
                self.assertTrue(tokens)
                for token in tokens:
                    self.assertGreater(len(token), 20)
                    for encoding in ("ascii", "utf-16-le"):
                        found = token.encode(encoding).hex().encode() in written
                        self.assertFalse(found, "token in the raw bytes")
                    self.assertFalse(token.encode() in written, "token in the text")
                count = 0
                for record, rebuilt in journal.replay(log):
                    expected = journal.plain(journal.snapshot(rebuilt))
                    self.assertEqual(record["state"], expected)
                    count += 1
                self.assertGreaterEqual(count, least(path, 5))

                def comparable(events):
                    return [
                        (e.from_server, e.message) for e in events
                        if e.message.name != "ConnectionInfo"
                    ]  # fmt: skip

                original, logged = session.load(path), session.load(log)
                self.assertEqual(logged.errors, [])
                self.assertEqual(
                    comparable(logged.events), comparable(original.events)
                )

    @staticmethod
    def bodies(path):
        for match in connections(path):
            receivers = {False: Receiver(), True: Receiver()}
            for datagram in match:
                receiver = receivers[datagram.from_server]
                for batch in receiver.feed(datagram.payload):
                    for kind, body in netcode.split_batch(batch):
                        if kind == netcode.NAMED_MESSAGE:
                            yield datagram.from_server, body


@unittest.skipUnless(CAPTURES, "no captures available")
class ClientAgainstCaptureTest(unittest.TestCase):
    """Nothing here leaves this computer: the capture plays the server."""

    def test_answers_the_real_server_like_the_real_client(self):
        for datagrams in (match for path in CAPTURES for match in connections(path)):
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
            self.assertEqual(requests, len(connections(path)))
            self.assertGreaterEqual(snapshots, least(path, 1001))

    def test_whole_game_through_a_bad_network(self):
        for match in (match for path in CAPTURES for match in connections(path)):
            receiver, batches = enet.Receiver(), []
            for datagram in match:
                if datagram.from_server:
                    batches += receiver.feed(datagram.payload)
            bodies = [b for batch in batches for k, b in netcode.split_batch(batch)
                      if k == netcode.NAMED_MESSAGE]  # fmt: skip
            expected = [protocol.decode_named(body)[1] for body in bodies]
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

    @unittest.skipUnless(CATALOG.exists(), "no card catalog extracted")
    def test_every_accepted_move_was_on_the_legal_list(self):
        cards, checked = catalog.load(CATALOG), Counter()
        for path in RECORDINGS:
            with self.subTest(path.name):
                state, previous = GameState(), None
                for message in (e.message for e in session.load(path).events):
                    guid, command = message.fields.get("card"), None
                    card = state.cards.get(guid) if isinstance(guid, str) else None
                    if state.phase is not Phase.SHOP or not card:
                        pass
                    elif message.name == "CastSpell":
                        command = protocol.cast_spell(card.id, message["target"])
                    elif message.name == "MoveCard" and message["zone"] != Zone.SPELL:
                        place = (card.zone, card.slot)
                        goal = (message["zone"], message["slot"])
                        by_player = place != goal and (
                            previous.name == "ModifyGold"
                            if card.zone == Zone.SHOP
                            else previous.name != "MoveCard"
                        )
                        if by_player:
                            command = protocol.move_card(card.id, *goal)
                    if command:
                        moves = legal_moves(state, cards)
                        legal = {c for move in moves for c in move.commands}
                        self.assertIn(command, legal, message)
                        checked[message.name] += 1
                    state.apply(message)
                    if message.name not in ("PlayFX", "PlayVO"):
                        previous = message
        self.assertGreater(sum(checked.values()), 0)
