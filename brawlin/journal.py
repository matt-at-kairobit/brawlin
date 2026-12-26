"""A log of one game: everything received, sent and decided, as JSON lines.

    with Journal.create("logs") as journal:
        with GameClient(host, port, token, journal=journal) as game:
            RandomBot(game, catalog).play()

Every line has a "type" and "t", the seconds since the start:

    start     when the game began, the log format version, and which strategy plays
    received  a server message: raw hex, name and decoded fields
    sent      one of our commands, likewise
    error     something that could not be decoded, with its raw hex
    state     the whole game state, at the start and end of each turn
    move      what the bot decided to do, or that the server ignored it
    rejoin    the connection was lost, why, and the wait before trying again
    end       placement, last round, and the error if one stopped the game

Lines are written at once, so a crash loses nothing. The login token is masked,
in the raw bytes too: the server sends it back to us.
"""

import json
import secrets
from collections.abc import Iterator
from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from time import perf_counter
from typing import Any

from .catalog import CardParams
from .protocol import Card, decode_named
from .state import GameState

VERSION = 1
_SHORTEST_SECRET = 8  # masking anything shorter would garble ordinary text


class Journal:
    def __init__(
        self,
        path: str | Path | None = None,
        catalog: dict[int, CardParams] | None = None,
        **about: Any,
    ):
        """Without a path, nothing is written. An existing file is an error.

        Anything in about is added to the first line.
        """
        self.path = Path(path) if path else None
        self._catalog = catalog or {}
        self._masks: dict[str, str] = {}
        self._placement: int | None = None
        self._round = 0
        self._start = perf_counter()
        self._file = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.path, "x", encoding="utf-8", newline="\n", buffering=1)
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self.write("start", version=VERSION, at=now, **about)

    @classmethod
    def create(
        cls,
        folder: str | Path,
        catalog: dict[int, CardParams] | None = None,
        **about: Any,
    ) -> "Journal":
        """A new file in folder, named after the current time."""
        name = f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{secrets.token_hex(2)}.jsonl"
        return cls(Path(folder) / name, catalog, **about)

    def __enter__(self) -> "Journal":
        return self

    def __exit__(self, kind, error, _traceback) -> None:
        self.close(f"{kind.__name__}: {error}" if kind else None)

    def close(self, error: str | None = None) -> None:
        if self._file:
            self.write("end", placement=self._placement, round=self._round, error=error)
            self._file.close()
            self._file = None

    def hide(self, secret: str) -> None:
        """Mask a secret from now on, wherever it turns up."""
        if len(secret) < _SHORTEST_SECRET:
            return
        stars = "*" * len(secret)
        self._masks[json.dumps(secret, ensure_ascii=False)[1:-1]] = stars
        for encoding in ("utf-8", "utf-16-le"):
            self._masks[secret.encode(encoding).hex()] = stars.encode(encoding).hex()

    def write(self, type_: str, **values: Any) -> None:
        if not self._file:
            return
        record = {"type": type_, "t": round(perf_counter() - self._start, 3)}
        record |= {key: plain(value, self._catalog) for key, value in values.items()}
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        for secret, mask in self._masks.items():
            line = line.replace(secret, mask)
        self._file.write(line + "\n")

    def received(self, body: bytes) -> None:
        self._message("received", body)

    def sent(self, body: bytes) -> None:
        self._message("sent", body)

    def _message(self, type_: str, body: bytes) -> None:
        if not self._file:
            return
        message = decode_named(body)[1]
        if message.name == "ConnectionInfo":
            self.hide(message["session"])
        self.write(type_, name=message.name, fields=message.fields, raw=body.hex())

    def error(self, text: str, raw: bytes) -> None:
        self.write("error", error=text, raw=raw.hex())

    def state(self, state: GameState, moment: str, applied: int) -> None:
        """Record the state after that many received messages.

        More may already have arrived by now, so the count is what makes the
        record exact.
        """
        self._placement, self._round = state.placement, state.round
        self.write("state", moment=moment, applied=applied, state=snapshot(state))


def snapshot(state: GameState) -> dict[str, Any]:
    names = (
        "phase", "round", "me", "gold", "health", "level", "gold_per_turn",
        "shop_locked", "next_opponent", "hero", "shop", "board", "hand",
        "treasures", "choice", "players", "placement",
    )  # fmt: skip
    return {name: getattr(state, name) for name in names}


def plain(value: Any, catalog: dict[int, CardParams] | None = None) -> Any:
    """The same value in JSON's terms, naming cards if there is a catalog."""
    if isinstance(value, Enum):
        return value.name.lower()
    if isinstance(value, dict):
        return {str(key): plain(item, catalog) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item, catalog) for item in value]
    if is_dataclass(value):
        named = {f.name: plain(getattr(value, f.name), catalog) for f in fields(value)}
        if isinstance(value, Card) and catalog and value.template in catalog:
            named = {"card": catalog[value.template].name} | named
        return named
    return value


def read(path: str | Path) -> Iterator[dict[str, Any]]:
    """The records of a log. A last line cut short by a crash is left out."""
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            if not line.endswith("\n"):
                return
            yield json.loads(line)


def replay(path: str | Path) -> Iterator[tuple[dict[str, Any], GameState]]:
    """Each state record, with the state rebuilt from the raw messages."""
    messages, state, applied = [], GameState(), 0
    for record in read(path):
        if record["type"] == "received":
            messages.append(bytes.fromhex(record["raw"]))
        elif record["type"] == "state":
            for body in messages[applied : record["applied"]]:
                state.apply(decode_named(body)[1])
            applied = record["applied"]
            yield record, state
