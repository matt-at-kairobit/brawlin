"""Turn a packet capture, a game recording or a bot's log into a list of decoded messages.

The client records every match as record_<guid>.txt: one line of version text,
then the server's actions back to back. Recordings hold no client commands and
no timing.
"""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import journal, netcode
from .capture import read_datagrams
from .enet import CONNECT, Receiver, parse_packet
from .protocol import Message, ProtocolError, Reader, decode_named, read_action

RECORDING_PREFIX = b"ClientVersion:["
JOURNAL_PREFIX = b'{"type":"start"'


@dataclass(frozen=True)
class Event:
    time: float | None  # seconds since the first packet; None in recordings
    from_server: bool
    message: Message


@dataclass
class Session:
    events: list[Event] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    skipped: Counter = field(default_factory=Counter)  # handshake, snapshots
    duplicates: int = 0
    missing: int = 0
    is_recording: bool = False


def load(path: str | Path) -> Session:
    """Load any of these files, telling them apart by content."""
    with open(path, "rb") as file:
        start = file.read(32)
    if start.startswith(JOURNAL_PREFIX):
        return _journal(path)
    if start.startswith(RECORDING_PREFIX):
        return _recording(path)
    return _capture(path)


def _journal(path: str | Path) -> Session:
    """Decoded again from the raw bytes, not read from the decoded fields."""
    session = Session()
    for record in journal.read(path):
        if record["type"] == "error":
            session.errors.append(f"{record['t']:.2f}s: {record['error']}")
        elif record["type"] in ("received", "sent"):
            message = decode_named(bytes.fromhex(record["raw"]))[1]
            from_server = record["type"] == "received"
            session.events.append(Event(record["t"], from_server, message))
    return session


def _recording(path: str | Path) -> Session:
    session = Session(is_recording=True)
    _, _, actions = Path(path).read_bytes().partition(b"\n")
    reader = Reader(actions)
    while reader.offset < len(actions):
        start = reader.offset
        try:
            message = read_action(reader)
        except (ValueError, OverflowError) as error:
            # Actions carry no length, so there is no way to skip a bad one.
            session.errors.append(f"byte {start} of {len(actions)}: {error}")
            break
        session.events.append(Event(None, True, message))
    return session


def _capture(path: str | Path) -> Session:
    session = Session()
    receivers = {False: Receiver(), True: Receiver()}
    start = connection = None
    for datagram in read_datagrams(path):
        start = datagram.time if start is None else start
        time = datagram.time - start
        try:
            if not datagram.from_server:
                opened = _connect_id(datagram.payload)
                if opened and opened != connection:
                    # A new match: sequence numbers start over on both sides.
                    connection = opened
                    _close(session, receivers)
                    receivers = {False: Receiver(), True: Receiver()}
            batches = list(receivers[datagram.from_server].feed(datagram.payload))
        except ValueError as error:
            session.errors.append(f"{time:.2f}s: {error}")
            continue
        for batch in batches:
            _decode(session, time, datagram.from_server, batch)
    _close(session, receivers)
    return session


def _connect_id(payload: bytes) -> bytes | None:
    first = next(parse_packet(payload), None)
    return first.header[40:44] if first and first.kind == CONNECT else None


def _close(session: Session, receivers: dict[bool, Receiver]) -> None:
    session.duplicates += sum(r.duplicates for r in receivers.values())
    session.missing += sum(r.missing for r in receivers.values())


def _decode(session: Session, time: float, from_server: bool, batch: bytes) -> None:
    try:
        for kind, body in netcode.split_batch(batch):
            if kind != netcode.NAMED_MESSAGE:
                session.skipped[kind] += 1
                continue
            is_action, message = decode_named(body)
            if is_action != from_server:
                raise ProtocolError(f"{message.name} sent in the wrong direction")
            session.events.append(Event(time, from_server, message))
    except (ValueError, IndexError, OverflowError) as error:
        session.errors.append(f"{time:.2f}s: {error}")
