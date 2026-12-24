"""ENet framing as used by the game (the ENet-CSharp fork).

Unlike stock ENet, the sent-time flag is bit 14 of the peer id.
"""

import struct
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterator

FLAG_SENT_TIME = 0x4000
FLAG_COMPRESSED = 0x8000

ACK, CONNECT, VERIFY, DISCONNECT, PING = 1, 2, 3, 4, 5
RELIABLE, UNRELIABLE, FRAGMENT, UNSEQUENCED = 6, 7, 8, 9
BANDWIDTH, THROTTLE = 10, 11

HEADER_SIZE = {
    ACK: 8, CONNECT: 48, VERIFY: 44, DISCONNECT: 8, PING: 4, RELIABLE: 6,
    UNRELIABLE: 8, FRAGMENT: 24, UNSEQUENCED: 8, BANDWIDTH: 12, THROTTLE: 16,
}  # fmt: skip


@dataclass(frozen=True)
class Command:
    kind: int
    channel: int
    sequence: int
    header: bytes
    payload: bytes = b""


def parse_packet(data: bytes) -> Iterator[Command]:
    peer = struct.unpack_from(">H", data)[0]
    if peer & FLAG_COMPRESSED:
        raise ValueError("compressed ENet packets are not supported")
    offset = 4 if peer & FLAG_SENT_TIME else 2
    while offset < len(data):
        kind = data[offset] & 0x0F
        if kind not in HEADER_SIZE:
            raise ValueError(f"unknown ENet command {kind}")
        size = HEADER_SIZE[kind]
        header = data[offset : offset + size]
        offset += size
        if len(header) != size:
            raise ValueError("truncated ENet command")
        payload = b""
        if kind in (RELIABLE, UNRELIABLE, FRAGMENT, UNSEQUENCED):
            length = struct.unpack_from(">H", header, 4 if kind == RELIABLE else 6)[0]
            payload = data[offset : offset + length]
            offset += length
            if len(payload) != length:
                raise ValueError("truncated ENet payload")
        channel, sequence = header[1], struct.unpack_from(">H", header, 2)[0]
        yield Command(kind, channel, sequence, header, payload)


@dataclass
class Receiver:
    """One direction of a session: drops resends, reorders, joins fragments."""

    commands: Counter = field(default_factory=Counter)
    duplicates: int = 0
    _next: dict[int, int] = field(default_factory=dict)
    _held: dict[int, dict[int, Command]] = field(default_factory=dict)
    _parts: dict[int, list[bytes]] = field(default_factory=dict)

    def feed(self, data: bytes) -> Iterator[bytes]:
        for command in parse_packet(data):
            yield from self.accept(command)

    def accept(self, command: Command) -> Iterator[bytes]:
        self.commands[command.kind] += 1
        if command.kind in (UNSEQUENCED, UNRELIABLE):
            yield command.payload
        elif command.kind in (RELIABLE, FRAGMENT):
            yield from self._reliable(command)

    def _reliable(self, command: Command) -> Iterator[bytes]:
        channel = command.channel
        expected = self._next.setdefault(channel, 1)
        held = self._held.setdefault(channel, {})
        ahead = (command.sequence - expected) & 0xFFFF
        if ahead >= 0x8000 or command.sequence in held:
            self.duplicates += 1
            return
        held[command.sequence] = command
        while (ready := held.pop(self._next[channel], None)) is not None:
            self._next[channel] = (self._next[channel] + 1) & 0xFFFF
            if ready.kind == RELIABLE:
                yield ready.payload
                continue
            count, number = struct.unpack_from(">II", ready.header, 8)
            parts = self._parts.setdefault(channel, [])
            parts.append(ready.payload)
            if number == count - 1:
                yield b"".join(parts)
                parts.clear()

    @property
    def missing(self) -> int:
        """Messages stuck behind a packet that was never captured."""
        return sum(len(held) for held in self._held.values())
