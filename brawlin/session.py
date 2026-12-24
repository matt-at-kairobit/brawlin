"""Turn a capture into a list of timed, decoded messages."""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import netcode
from .capture import read_datagrams
from .enet import Receiver
from .protocol import Message, ProtocolError, decode_named


@dataclass(frozen=True)
class Event:
    time: float  # seconds since the first packet
    from_server: bool
    message: Message


@dataclass
class Session:
    events: list[Event] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    skipped: Counter = field(default_factory=Counter)  # handshake, time sync
    duplicates: int = 0
    missing: int = 0


def load(path: str | Path) -> Session:
    session = Session()
    receivers = {False: Receiver(), True: Receiver()}
    start = None
    for datagram in read_datagrams(path):
        start = datagram.time if start is None else start
        time = datagram.time - start
        try:
            batches = list(receivers[datagram.from_server].feed(datagram.payload))
        except ValueError as error:
            session.errors.append(f"{time:.2f}s: {error}")
            continue
        for batch in batches:
            _decode(session, time, datagram.from_server, batch)
    session.duplicates = sum(r.duplicates for r in receivers.values())
    session.missing = sum(r.missing for r in receivers.values())
    return session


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
