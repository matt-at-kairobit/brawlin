"""The client's end of an ENet connection, without a socket or a clock.

The caller passes in received datagrams and the time in seconds, and sends
whatever flush() returns. Timing rules and limits are ENet's, with the settings
the game uses.
"""

import secrets
import struct
from dataclasses import dataclass
from enum import Enum

from . import enet

MTU = 1280
PING_INTERVAL = 0.5
TIMEOUT_LIMIT = 32  # give up once the resend delay has grown this much...
TIMEOUT_MINIMUM = 5.0  # ...and this long has passed,
TIMEOUT_MAXIMUM = 30.0  # or after this long regardless
FIRST_ROUND_TRIP = 0.5  # assumed until measured

CONTROL = 0xFF  # channel for connect, ping and disconnect
MUST_ACK = 0x80
UNSEQUENCED_FLAG = 0x40
NO_PEER = 0xFFF
MAX_COMMANDS = 32  # per datagram


class State(Enum):
    CONNECTING = "connecting"
    CONNECTED = "connected"
    CLOSED = "closed"


@dataclass
class _Reliable:
    data: bytes
    first_sent: float | None = None
    last_sent: float = 0.0
    delay: float = 0.0
    first_delay: float = 0.0


class Link:
    def __init__(self, now: float, connect_id: int | None = None):
        self.state = State.CONNECTING
        self.reason = ""  # why it closed
        self.closed_by_server = False
        self.dropped = 0  # malformed or stray datagrams
        self.resends = 0
        self.round_trip = FIRST_ROUND_TRIP
        self._variance = 0.0
        self._measured = False
        self._peer, self._session = NO_PEER, 0
        self._connect_id = secrets.randbits(32) if connect_id is None else connect_id
        self._last_heard = now
        self._sequence: dict[int, int] = {}
        self._group = 0
        self._acks: list[bytes] = []
        self._unacked: dict[tuple[int, int], _Reliable] = {}
        self._loose: list[bytes] = []  # sent once, never acknowledged
        self._receiver = enet.Receiver()
        body = struct.pack(
            ">HBBIIIIIIIIII",
            0, 0xFF, 0xFF, MTU, 0x10000, 1, 0, 0, 5000, 2, 2, self._connect_id, 0,
        )  # fmt: skip
        self._reliable(enet.CONNECT, CONTROL, body)

    @property
    def unacknowledged(self) -> int:
        return len(self._unacked)

    def send(self, payload: bytes) -> None:
        """Queue a message that is resent until the server has it."""
        self._require_connected()
        if len(payload) > MTU - 10:
            raise ValueError("message too large: sending fragments is not supported")
        self._reliable(enet.RELIABLE, 0, struct.pack(">H", len(payload)) + payload)

    def send_unsequenced(self, payload: bytes) -> None:
        """Queue a message that may be lost or arrive out of order."""
        self._require_connected()
        self._group = (self._group + 1) & 0xFFFF
        kind = enet.UNSEQUENCED | UNSEQUENCED_FLAG
        header = struct.pack(">BBHHH", kind, 0, 0, self._group, len(payload))
        self._loose.append(header + payload)

    def disconnect(self) -> list[bytes]:
        """Close now; returns the last datagrams to send."""
        if self.state is not State.CONNECTED:
            self._close("closed before connecting")
            return []
        kind = enet.DISCONNECT | UNSEQUENCED_FLAG
        sequence = self._next_sequence(CONTROL)
        self._loose.append(struct.pack(">BBHI", kind, CONTROL, sequence, 0))
        datagrams = self._pack([*self._acks, *self._loose], None)
        self._close("closed by us")
        return datagrams

    def receive(self, data: bytes, now: float) -> list[bytes]:
        """Take one datagram; returns the complete messages it released."""
        if self.state is State.CLOSED:
            return []
        try:
            peer = struct.unpack_from(">H", data)[0]
            commands = list(enet.parse_packet(data))
        except (ValueError, struct.error):
            self.dropped += 1
            return []
        # The server addresses us as peer 0, plus the session bits it assigned.
        verifying = self.state is State.CONNECTING
        if peer & 0x0FFF or not verifying and peer >> 12 & 3 != self._session:
            self.dropped += 1
            return []
        sent = data[2:4] if peer & enet.FLAG_SENT_TIME else None
        messages: list[bytes] = []
        for command in commands:
            if self.state is State.CONNECTING and not self._verify(command):
                self.dropped += 1
                break
            self._last_heard = now
            if command.header[0] & MUST_ACK and sent is not None:
                # Resends too: the server repeats itself when our ACK was lost.
                sequence = command.header[2:4]
                head = bytes([enet.ACK, command.channel]) + sequence
                self._acks.append(head + sequence + sent)
            if command.kind == enet.ACK:
                self._acknowledged(command, now)
            elif command.kind == enet.DISCONNECT:
                code = struct.unpack_from(">I", command.header, 4)[0]
                self.closed_by_server = True
                self._close(f"closed by the server (code {code})")
                break
            else:
                messages.extend(self._receiver.accept(command))
        return messages

    def flush(self, now: float) -> list[bytes]:
        """Everything due by now: ACKs, new messages, resends and pings."""
        due: list[_Reliable] = []
        if self.state is not State.CLOSED:
            for message in self._unacked.values():
                if message.first_sent is None:
                    due.append(message)
                elif now - message.last_sent >= message.delay:
                    if self._given_up(message, now):
                        self._close("timed out")
                        return []
                    message.delay *= 2
                    self.resends += 1
                    due.append(message)
            quiet = now - self._last_heard >= PING_INTERVAL
            if self.state is State.CONNECTED and quiet and not self._unacked:
                due.append(self._reliable(enet.PING, CONTROL, b""))
        for message in due:
            if message.first_sent is None:
                message.first_sent = now
                message.delay = self.round_trip + 4 * self._variance
                message.first_delay = message.delay
            message.last_sent = now
        # Datagrams carry a send time only when something in them needs an ACK.
        commands = [*self._acks, *(m.data for m in due), *self._loose]
        self._acks, self._loose = [], []
        return self._pack(commands, now if due else None)

    def _given_up(self, message: _Reliable, now: float) -> bool:
        waited = now - message.first_sent
        backed_off = message.delay >= message.first_delay * TIMEOUT_LIMIT
        return waited >= TIMEOUT_MAXIMUM or backed_off and waited >= TIMEOUT_MINIMUM

    def _pack(self, commands: list[bytes], now: float | None) -> list[bytes]:
        peer = self._peer | self._session << 12
        if now is None:
            header = struct.pack(">H", peer)
        else:
            time = int(now * 1000) & 0xFFFF
            header = struct.pack(">HH", peer | enet.FLAG_SENT_TIME, time)
        datagrams, current, count = [], header, 0
        for command in commands:
            if count == MAX_COMMANDS or len(current) + len(command) > MTU:
                datagrams.append(current)
                current, count = header, 0
            current += command
            count += 1
        return [*datagrams, current] if count else datagrams

    def _verify(self, command: enet.Command) -> bool:
        if command.kind != enet.VERIFY:
            return False
        fields = struct.unpack(">HBBIIIIIIIII", command.header[4:])
        if fields[-1] != self._connect_id:
            return False
        self._peer, self._session = fields[0] & 0x0FFF, fields[2] & 3
        # VERIFY doubles as the acknowledgement of CONNECT.
        self._unacked.pop((CONTROL, 1), None)
        self.state = State.CONNECTED
        return True

    def _acknowledged(self, command: enet.Command, now: float) -> None:
        sequence, sent = struct.unpack_from(">HH", command.header, 4)
        message = self._unacked.pop((command.channel, sequence), None)
        if message is None or message.first_sent is None:
            return
        # The echoed time says which of our sends got through.
        sample = ((int(now * 1000) - sent) & 0xFFFF) / 1000
        if sample > TIMEOUT_MAXIMUM:
            return
        if not self._measured:
            self.round_trip, self._variance = sample, sample / 2
            self._measured = True
            return
        error = sample - self.round_trip
        self._variance += (abs(error) - self._variance) / 4
        self.round_trip += error / 8

    def _reliable(self, kind: int, channel: int, body: bytes) -> _Reliable:
        sequence = self._next_sequence(channel)
        header = struct.pack(">BBH", kind | MUST_ACK, channel, sequence)
        message = _Reliable(header + body)
        self._unacked[channel, sequence] = message
        return message

    def _next_sequence(self, channel: int) -> int:
        sequence = (self._sequence.get(channel, 0) + 1) & 0xFFFF
        self._sequence[channel] = sequence
        return sequence

    def _require_connected(self) -> None:
        if self.state is not State.CONNECTED:
            raise ConnectionError(self.reason or "not connected yet")

    def _close(self, reason: str) -> None:
        self.state, self.reason = State.CLOSED, reason
        self._unacked.clear()
