"""Unity Netcode for GameObjects envelope: batches, headers, name hashes."""

import struct
from typing import Iterator

CONNECTION_APPROVED = 2
CONNECTION_REQUEST = 3
NAMED_MESSAGE = 6
SNAPSHOT = 12

TICK_RATE = 30
CONFIG_HASH = bytes.fromhex("5fe07c618a2f59d2")  # client 0.74.16

_MASK = 0xFFFFFFFF
_P1, _P2, _P3, _P4, _P5 = 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1


def _rotl(value: int, bits: int) -> int:
    value &= _MASK
    return (value << bits | value >> (32 - bits)) & _MASK


def xxhash32(data: bytes) -> int:
    offset, size = 0, len(data)
    if size >= 16:
        lanes = [_P1 + _P2, _P2, 0, -_P1]
        while offset + 16 <= size:
            for i, word in enumerate(struct.unpack_from("<4I", data, offset)):
                lanes[i] = _rotl(lanes[i] + word * _P2, 13) * _P1
            offset += 16
        value = sum(_rotl(lane, bits) for lane, bits in zip(lanes, (1, 7, 12, 18)))
    else:
        value = _P5
    value += size
    while offset + 4 <= size:
        word = struct.unpack_from("<I", data, offset)[0]
        value = _rotl(value + word * _P3, 17) * _P4
        offset += 4
    for byte in data[offset:]:
        value = _rotl(value + byte * _P5, 11) * _P1
    value &= _MASK
    value = (value ^ value >> 15) * _P2 & _MASK
    value = (value ^ value >> 13) * _P3 & _MASK
    return value ^ value >> 16


def pack_uint(value: int) -> bytes:
    """Low two bits hold how many extra bytes follow."""
    for extra in range(4):
        if value < 1 << (8 * (extra + 1) - 2):
            return (value << 2 | extra).to_bytes(extra + 1, "little")
    raise ValueError(f"{value} is too large to pack")


def unpack_uint(data: bytes, offset: int) -> tuple[int, int]:
    size = (data[offset] & 3) + 1
    return int.from_bytes(data[offset : offset + size], "little") >> 2, offset + size


def split_batch(data: bytes) -> Iterator[tuple[int, bytes]]:
    """Yield (message type, body) for each message in a batch."""
    count, offset = struct.unpack_from("<H", data)[0], 2
    for _ in range(count):
        kind, offset = unpack_uint(data, offset)
        size, offset = unpack_uint(data, offset)
        body = data[offset : offset + size]
        if len(body) != size:
            raise ValueError("truncated netcode message")
        offset += size
        yield kind, body
    if offset != len(data):
        raise ValueError(f"{len(data) - offset} unread bytes after batch")


def build(kind: int, body: bytes) -> bytes:
    """A batch holding one message."""
    return b"\x01\x00" + pack_uint(kind) + pack_uint(len(body)) + body


def build_named(name: str, payload: bytes) -> bytes:
    return build(NAMED_MESSAGE, struct.pack("<Q", xxhash32(name.encode())) + payload)


def build_connection_request(token: str) -> bytes:
    data = token.encode("ascii")
    return build(CONNECTION_REQUEST, CONFIG_HASH + struct.pack("<i", len(data)) + data)


def build_snapshot(tick: int, sequence: int) -> bytes:
    """An empty snapshot: the game sends one per tick and never fills it."""
    return build(SNAPSHOT, struct.pack("<iH12x", tick, sequence & 0xFFFF))
