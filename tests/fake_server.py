"""A stand-in game server on this computer, for testing the client.

It deliberately builds its packets by hand instead of using brawlin.transport,
so a mistake there cannot cancel itself out. It can lose, repeat and reorder
packets in both directions.
"""

import random
import socket
import struct
import threading
import time

from brawlin import enet, netcode, protocol

PEER = 0x285
CONFIG_HASH = bytes.fromhex("5fe07c618a2f59d2")  # as captured, not imported
FRAGMENT_SIZE = 1252
WINDOW = 32


def action(kind, payload=b""):
    body = struct.pack("<HQ", kind, 0) + payload
    return netcode.build_named(protocol.ACTION_RPC, body)


class FakeServer:
    def __init__(self, token, script=(), replies=None, loss=0.0, seed=1, game=None,
                 drop=None):
        self.token = token
        self.replies = replies or {}  # client command -> batches to answer with
        self.game = game  # or a FakeGame that decides the answers
        self.loss = loss
        self.drop = drop  # command -> "close" or "vanish" to lose the connection
        self.down = 0  # connection attempts to leave unanswered
        self.refuse = False  # turn away anyone who connects
        self.joins = 0
        self.tries = set()  # connect ids seen
        self.commands = []  # decoded client commands, in order
        self.snapshots = []  # (tick, sequence)
        self.pings = 0
        self.problems = []
        self.disconnected = False
        self.silent = False
        self._script = list(script)
        self._random = random.Random(seed)
        self._receiver = enet.Receiver()
        self._address = None
        self._connect_id = None
        self._outgoing, self._unacked = [], {}  # frames; (channel, seq) -> [frame, due]
        self._late = None
        self._sequence = 0
        self._stop = threading.Event()
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.bind(("127.0.0.1", 0))
        self._socket.settimeout(0.005)
        self.port = self._socket.getsockname()[1]
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        self._socket.close()

    def kick(self):
        self._transmit(struct.pack(">BBHI", 0x44, 0xFF, 2, 7))

    def say(self, batch):
        """Queue a message, split into fragments when it is large."""
        first = self._sequence + 1
        parts = [
            batch[at : at + FRAGMENT_SIZE] for at in range(0, len(batch), FRAGMENT_SIZE)
        ]
        for number, part in enumerate(parts):
            self._sequence += 1
            sequence = self._sequence & 0xFFFF
            if len(parts) == 1:
                frame = struct.pack(">BBHH", 0x86, 0, sequence, len(part))
            else:
                frame = struct.pack(
                    ">BBHHHIIII", 0x88, 0, sequence, first & 0xFFFF, len(part),
                    len(parts), number, len(batch), number * FRAGMENT_SIZE,
                )  # fmt: skip
            self._outgoing.append(((0, sequence), frame + part))

    def _run(self):
        while True:
            stopping = self._stop.is_set()
            try:
                data, address = self._socket.recvfrom(65536)
                if self._random.random() >= self.loss:
                    self._datagram(data, address)
            except TimeoutError:
                if stopping:
                    return  # only once we have read all that arrived
            except ConnectionResetError:
                pass  # the client has gone
            except Exception as error:
                self.problems.append(repr(error))
            self._pump()

    def _pump(self):
        now = time.perf_counter()
        if self.game and self.joins:
            for batch in self.game.tick():
                self.say(batch)
        while self._outgoing and len(self._unacked) < WINDOW:
            key, frame = self._outgoing.pop(0)
            self._unacked[key] = [frame, 0]
        for entry in self._unacked.values():
            if now >= entry[1]:
                entry[1] = now + 0.05
                self._transmit(entry[0])

    def _transmit(self, frame):
        if self._address is None or self.silent:
            return
        stamp = int(time.perf_counter() * 1000) & 0xFFFF
        data = struct.pack(">HH", 0x5000, stamp) + frame
        if self._random.random() < self.loss:
            return
        if self.loss and self._late is None and self._random.random() < 0.2:
            self._late = data  # goes out after the next one
            return
        repeat = 2 if self._random.random() < self.loss else 1
        for _ in range(repeat):
            self._socket.sendto(data, self._address)
        if self._late is not None:
            self._socket.sendto(self._late, self._address)
            self._late = None

    def _datagram(self, data, address):
        header = struct.unpack_from(">H", data)[0]
        commands = list(enet.parse_packet(data))
        if commands[0].kind != enet.CONNECT and address != self._address:
            return  # left over from a connection that was dropped
        timed = bool(header & enet.FLAG_SENT_TIME)
        if commands[0].kind == enet.CONNECT:
            self._connect(commands[0], header, address)
            return
        if header & 0x3FFF != 0x1000 | PEER:
            self.problems.append(f"bad peer or session {header:#x}")
        for command in commands:
            if command.header[0] & 0x80:
                if not timed:
                    self.problems.append("reliable command without a send time")
                reply = command.header[2:4]
                self._transmit(
                    bytes([1, command.channel]) + reply + reply + data[2:4]
                )
            if command.kind == enet.ACK:
                sequence = struct.unpack_from(">H", command.header, 4)[0]
                self._unacked.pop((command.channel, sequence), None)
            elif command.kind == enet.PING:
                self.pings += 1
            elif command.kind == enet.DISCONNECT:
                self.disconnected = True
            for batch in self._receiver.accept(command):
                for kind, body in netcode.split_batch(batch):
                    self._message(kind, body)

    def _connect(self, command, header, address):
        connect_id = command.header[40:44]
        if header != 0x4FFF:
            self.problems.append(f"bad connect header {header:#x}")
        self.tries.add(connect_id)
        if len(self.tries) - self.joins <= self.down and self._connect_id is None:
            return
        if self._connect_id not in (None, connect_id):
            self.problems.append("connect id changed between tries")
            return
        if self._connect_id is None:
            self._connect_id, self._address = connect_id, address
            verify = struct.pack(">BBHHBB", 0x83, 0xFF, 1, PEER, 1, 1)
            verify += command.header[8:40] + connect_id
            self._outgoing.append(((0xFF, 1), verify))

    def _message(self, kind, body):
        if kind == netcode.CONNECTION_REQUEST:
            size = struct.unpack_from("<i", body, 8)[0]
            wrong = body[:8] != CONFIG_HASH or body[12:] != self.token.encode()
            if wrong or self.refuse:
                self.kick()
                return
            if size != len(self.token):
                self.problems.append("bad token length")
            self.say(b"\x01\x00\x08\x40" + struct.pack("<Qii", 1, 0, 0))
            self.joins += 1
            if self.game:
                script = self.game.start() if self.joins == 1 else self.game.rejoin()
            for batch in script if self.game else self._script:
                self.say(batch)
        elif kind == netcode.SNAPSHOT:
            tick, sequence = struct.unpack_from("<iH", body)
            self.snapshots.append((tick, sequence))
        else:
            name = protocol.decode_named(body)[1]
            self.commands.append(name)
            answers = self.replies.get(name.name, ())
            if self.game:
                answers = self.game.command(name)
            how = self.drop(name) if self.drop else None
            if how:  # the command got through, but the answer does not
                self._hang_up(how == "close")
                return
            for batch in answers:
                self.say(batch)

    def _hang_up(self, tell):
        if tell:
            self.kick()
        self._address = self._connect_id = self._late = None
        self._outgoing, self._unacked, self._sequence = [], {}, 0
        self._receiver = enet.Receiver()
