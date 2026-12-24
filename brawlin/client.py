"""A game client: connects, stays connected, and exchanges game messages.

It has no default server, and it does not log in: the caller supplies the
address and the session token (see docs/login.md).

    with GameClient(host, port, token) as game:
        while True:
            for message in game.poll(0.1):
                ...
            game.send(protocol.roll())
"""

import select
import socket
import struct
from time import perf_counter

from . import netcode
from .journal import Journal
from .protocol import Message, decode_named
from .transport import Link, State


class Refused(ConnectionError):
    """The server answered, and turned us away."""


class GameClient:
    """Call poll() at least once a second: it also does the heartbeats."""

    def __init__(
        self,
        host: str,
        port: int,
        token: str,
        timeout: float = 10.0,
        journal: Journal | None = None,  # where to log the game
    ):
        self.journal = journal or Journal()
        self.journal.hide(token)
        self.client_id: int | None = None  # set once the server lets us in
        self.errors: list[str] = []  # messages that could not be decoded
        self._waiting: list[Message] = []  # received, not yet returned by poll()
        self._address, self._token, self._timeout = (host, port), token, timeout
        self._open()

    def reconnect(self) -> None:
        """Join again after the connection was lost, as the same player.

        The game's own client does the same: same address, same token. The
        server then sends the whole game again, starting with ConnectionInfo.
        """
        self.close(wait=0)
        self._open()

    def _open(self) -> None:
        self.client_id = None
        self._first_tick, self._joined, self._last_tick, self._sent = 0, 0.0, 0, 0
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            self._socket.connect(self._address)
            self._socket.setblocking(False)
            self._link = Link(perf_counter())
            deadline = perf_counter() + self._timeout
            self._wait(lambda: self._link.state is State.CONNECTED, deadline)
            self._link.send(netcode.build_connection_request(self._token))
            self._wait(lambda: self.client_id is not None, deadline)
        except BaseException:
            self.close(wait=0)
            raise

    def __enter__(self) -> "GameClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def connected(self) -> bool:
        return self._link.state is State.CONNECTED

    @property
    def undelivered(self) -> int:
        """Commands and pings the server has not confirmed receiving."""
        return self._link.unacknowledged

    @property
    def round_trip(self) -> float:
        return self._link.round_trip

    def send(self, batch: bytes) -> None:
        """Send a command built by one of the protocol functions."""
        self._link.send(batch)
        for _, body in netcode.split_batch(batch):
            self.journal.sent(body)
        self._read()
        self._flush()

    def poll(self, timeout: float = 0.0) -> list[Message]:
        """Messages received, waiting up to timeout seconds for the first.

        Raises ConnectionError once the connection is gone and everything
        received before that has been returned.
        """
        deadline = perf_counter() + timeout
        while True:
            self._step(deadline)
            if self._waiting:
                messages, self._waiting = self._waiting, []
                return messages
            if not self.connected:
                raise ConnectionError(self._link.reason)
            if perf_counter() >= deadline:
                return []

    def close(self, wait: float = 1.0) -> None:
        """Disconnect, first giving unacknowledged commands time to arrive."""
        if self._socket.fileno() < 0:
            return
        try:
            link = getattr(self, "_link", None)
            if link is not None:
                deadline = perf_counter() + wait
                while self.connected and link.unacknowledged:
                    if perf_counter() >= deadline:
                        break
                    self._step(deadline)
                for datagram in link.disconnect():
                    self._transmit(datagram)
        finally:
            self._socket.close()

    def _wait(self, done, deadline: float) -> None:
        while not done():
            if self._link.state is State.CLOSED:
                kind = Refused if self._link.closed_by_server else ConnectionError
                raise kind(self._link.reason)
            if perf_counter() >= deadline:
                raise TimeoutError("the server did not answer in time")
            self._step(deadline)

    def _step(self, deadline: float) -> None:
        """Read what has arrived, send what is due, wait briefly for more."""
        # Read first: after a slow caller, the ACKs that prove the connection
        # is alive are already here, and must count before anything times out.
        self._read()
        self._flush()
        wait = min(max(deadline - perf_counter(), 0), 0.01)
        if select.select([self._socket], [], [], wait)[0]:
            self._read()
            self._flush()

    def _read(self) -> None:
        while True:
            try:
                data = self._socket.recv(65536)
            except BlockingIOError:
                return
            except ConnectionResetError:
                # Windows reports "nothing listening there" this way. It can be
                # a blip once connected, where the usual timeout decides.
                if self._link.state is State.CONNECTING:
                    raise ConnectionError("nothing is listening there") from None
                continue
            except OSError:
                return  # the network is down; the usual timeout decides
            for batch in self._link.receive(data, perf_counter()):
                self._handle(batch)

    def _handle(self, batch: bytes) -> None:
        try:
            for kind, body in netcode.split_batch(batch):
                self._message(kind, body)
        except (ValueError, IndexError, struct.error) as error:
            self._error(f"bad batch: {error}", batch)

    def _message(self, kind: int, body: bytes) -> None:
        if kind == netcode.CONNECTION_APPROVED:
            self.client_id, tick = struct.unpack_from("<Qi", body)
            self._first_tick = self._last_tick = tick
            self._joined = perf_counter()
        elif kind == netcode.NAMED_MESSAGE:
            try:
                message = decode_named(body)[1]
            except (ValueError, IndexError, OverflowError) as error:
                self._error(str(error), body)
            else:
                self.journal.received(body)
                self._waiting.append(message)
        else:
            self._error(f"unexpected netcode message type {kind}", body)

    def _error(self, text: str, raw: bytes) -> None:
        self.errors.append(text)
        self.journal.error(text, raw)

    def _flush(self) -> None:
        now = perf_counter()
        if self.client_id is not None and self.connected:
            tick = self._first_tick + int((now - self._joined) * netcode.TICK_RATE)
            if tick > self._last_tick:  # late ticks are skipped, as in the game
                snapshot = netcode.build_snapshot(tick, self._sent)
                self._link.send_unsequenced(snapshot)
                self._last_tick, self._sent = tick, self._sent + 1
        for datagram in self._link.flush(now):
            self._transmit(datagram)

    def _transmit(self, datagram: bytes) -> None:
        try:
            self._socket.send(datagram)
        except OSError:  # a full buffer, or no network right now
            pass  # same as a lost packet: anything important is resent
