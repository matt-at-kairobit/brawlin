"""Read UDP datagrams out of a pcapng file (pktmon or Wireshark)."""

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

GAME_PORT = 7777


@dataclass(frozen=True)
class Datagram:
    time: float  # seconds since the epoch
    from_server: bool
    payload: bytes


def _frames(data: bytes) -> Iterator[tuple[float, bytes]]:
    """Yield (time, frame) for every enhanced packet block."""
    offset, resolutions = 0, []
    while offset + 12 <= len(data):
        kind, length = struct.unpack_from("<II", data, offset)
        if length < 12 or offset + length > len(data):
            return  # capture cut off mid-block
        if kind == 0x0A0D0D0A:
            if data[offset + 8 : offset + 12] != b"\x4d\x3c\x2b\x1a":
                raise ValueError("only little-endian pcapng is supported")
            resolutions = []
        elif kind == 1:
            resolutions.append(_resolution(data[offset + 16 : offset + length - 4]))
        elif kind == 6:
            iface, high, low, size = struct.unpack_from("<IIII", data, offset + 8)
            start = offset + 28
            yield (high << 32 | low) * resolutions[iface], data[start : start + size]
        offset += length


def _resolution(options: bytes) -> float:
    offset = 0
    while offset + 4 <= len(options):
        code, size = struct.unpack_from("<HH", options, offset)
        if code == 0:
            break
        if code == 9:
            value = options[offset + 4]
            return 2.0 ** -(value & 0x7F) if value & 0x80 else 10.0**-value
        offset += 4 + (size + 3 & ~3)
    return 1e-6


def read_datagrams(path: str | Path, port: int = GAME_PORT) -> Iterator[Datagram]:
    data = Path(path).read_bytes()
    if data[:4] != b"\n\r\r\n":
        raise ValueError(f"{path} is not a pcapng file")
    for time, frame in _frames(data):
        # Works for Ethernet and Wi-Fi link layers: both end in the IPv4 ethertype.
        start = frame.find(b"\x08\x00\x45", 0, 60)
        if start < 0:
            continue
        ip = frame[start + 2 :]
        if len(ip) < 28 or ip[9] != 17 or struct.unpack_from(">H", ip, 6)[0] & 0x3FFF:
            continue
        source, dest, size = struct.unpack_from(">HHH", ip, 20)
        if port in (source, dest):
            yield Datagram(time, source == port, ip[28 : 20 + size])
