"""Game messages: what the server says and what the client asks for.

Class and field names come from the client's own IL2CPP metadata
(GLG.Transport.Actions / GLG.Transport.Models). Decoding is strict: a message
must be consumed to the last byte or ProtocolError is raised.
"""

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Callable

from . import netcode

ACTION_RPC = "QueueActionRPC"
CLIENT_COMMANDS = (
    "MoveCard", "CastSpell", "SellCard", "Roll", "Lock", "Brawl",
    "SelectChoice", "ConfirmChoice", "Concede",
)  # fmt: skip
NAMES = {netcode.xxhash32(n.encode()): n for n in (ACTION_RPC, *CLIENT_COMMANDS)}
# Someone's emote comes at once, outside the queue. We only know the hash of the name.
EMOTE = "Emote"
NAMES[0xA31F7E3B] = EMOTE
SAID_BY_SERVER = ACTION_RPC, EMOTE
NO_GUID = "0" * 32


class ProtocolError(ValueError):
    pass


class Zone(IntEnum):
    NONE = 0
    CHARACTER = 1
    SPELL = 2
    TREASURE = 3
    HERO = 4
    HAND = 5
    SHOP = 6
    GRAVEYARD = 7
    SYSTEM = 8


class AttackType(IntEnum):
    MELEE = 0
    RANGED = 1


class Reader:
    def __init__(self, data: bytes):
        self.data, self.offset = data, 0

    def take(self, size: int) -> bytes:
        chunk = self.data[self.offset : self.offset + size]
        if size < 0 or len(chunk) != size:
            raise ProtocolError(f"needed {size} bytes at {self.offset}")
        self.offset += size
        return chunk

    def u8(self) -> int:
        return self.take(1)[0]

    def boolean(self) -> bool:
        value = self.u8()
        if value > 1:
            raise ProtocolError(f"bad bool {value} at {self.offset - 1}")
        return bool(value)

    def i16(self) -> int:
        return struct.unpack("<h", self.take(2))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.take(4))[0]

    def f32(self) -> float:
        return struct.unpack("<f", self.take(4))[0]

    def guid(self) -> str:
        return self.take(16).hex()

    def string(self) -> str:
        return self.take(self.i32() * 2).decode("utf-16-le")

    def array(self, item: Callable[[], Any]) -> list:
        return [item() for _ in range(self.i32())]

    def nullable(self, item: Callable[[], Any]) -> Any:
        """Reference types are preceded by an is-null byte."""
        return None if self.boolean() else item()

    def objects(self, item: Callable[[], Any]) -> list:
        return self.array(lambda: self.nullable(item))

    def finish(self) -> None:
        if self.offset != len(self.data):
            raise ProtocolError(f"{len(self.data) - self.offset} unread bytes")


@dataclass(frozen=True)
class Card:
    id: str
    template: int
    locked: bool
    targeted: bool
    golden: bool
    movable: bool
    makes_pair: bool
    makes_triple: bool
    zone: Zone
    slot: int
    cost: int
    attack: int
    health: int
    counter: int
    damage: int
    subtypes: list[int] | None
    keywords: list[int] | None
    valid_targets: list[str] | None
    player: str
    art: str
    name: str
    frame: str


def _card(r: Reader) -> Card:
    card_id, template = r.guid(), r.i32()
    if not r.boolean():
        raise ProtocolError("card without a delta: layout not seen yet")
    flags = [r.boolean() for _ in range(6)]
    zone, numbers = Zone(r.u8()), [r.i32() for _ in range(6)]
    # The two override arrays have always been null so far. 16-bit elements are
    # assumed, since that is how the card catalog stores both.
    subtypes = r.nullable(lambda: r.array(r.i16))
    keywords = r.nullable(lambda: r.array(r.i16))
    targets = r.nullable(lambda: r.array(r.guid))
    if r.guid() != card_id:
        raise ProtocolError("card id and delta id differ")
    text = [r.string() for _ in range(4)]
    return Card(
        card_id, template, *flags, zone, *numbers, subtypes, keywords, targets, *text
    )


@dataclass(frozen=True)
class Player:
    health: int
    gold: int
    experience: int
    next_level_experience: int
    level: int
    place: int
    win_streak: int
    treasures: int
    alignment: int  # Subtype: 11 good, 12 evil, 32767 none
    id: str
    name: str
    hero_id: str | None
    hero_template: int | None


def _player(r: Reader) -> Player:
    numbers = [r.i32() for _ in range(8)]
    alignment, player_id, name = r.i16(), r.string(), r.string()
    hero = (r.guid(), r.i32()) if r.boolean() else (None, None)
    return Player(*numbers, alignment, player_id, name, *hero)


def _hero_choice(r: Reader) -> dict:
    card, owned = _card(r), r.boolean()
    prices = r.objects(lambda: {"code": r.string(), "amount": r.i32()})
    return {"card": card, "owned": owned, "prices": prices}


# id -> (name, [(field, reader)])
_ACTIONS: dict[int, tuple[str, list[tuple[str, Callable[[Reader], Any]]]]] = {
    1: ("ConnectionInfo", [
        ("session", Reader.string), ("build", Reader.string),
        ("server_ip", Reader.string), ("card_database", Reader.string),
    ]),
    2: ("AddPlayer", [("player", _player)]),
    3: ("PresentDiscover", [
        ("text", Reader.string), ("can_skip", Reader.boolean),
        ("skip_value", Reader.i32),
        ("choices", lambda r: r.objects(lambda: _card(r))),
        ("replace_choices", lambda r: r.objects(lambda: _card(r))),
    ]),
    4: ("PresentHeroDiscover", [
        ("text", Reader.string), ("can_skip", Reader.boolean),
        ("choices", lambda r: r.objects(lambda: _hero_choice(r))),
    ]),
    5: ("ModifyGold", [("player", Reader.string), ("change", Reader.i32)]),
    6: ("ModifyXP", [("player", Reader.string), ("change", Reader.i32)]),
    7: ("ModifyNextLevelXP", [("player", Reader.string), ("value", Reader.i32)]),
    8: ("ModifyLevel", [("player", Reader.string), ("change", Reader.i32)]),
    9: ("UpdateEmotes", [
        ("player", Reader.string), ("emotes", lambda r: r.array(r.string)),
    ]),
    10: ("Roll", []),
    11: ("CreateCard", [("card", _card)]),
    12: ("RemoveCard", [("card", Reader.guid)]),
    13: ("MoveCard", [
        ("card", Reader.guid), ("zone", lambda r: Zone(r.u8())), ("slot", Reader.i32),
    ]),
    14: ("CastSpell", [("card", Reader.guid), ("target", Reader.guid)]),
    16: ("TransformCard", [("card", Reader.guid)]),
    17: ("EnterIntroPhase", []),
    18: ("EnterShopPhase", [
        ("player", _player), ("next_opponent", Reader.string),
        ("round", Reader.i32), ("gold_per_turn", Reader.i32),
    ]),
    19: ("EnterResultsPhase", [
        ("player", _player), ("next_tutorial", Reader.i32),
        ("placement", Reader.i32), ("dust", Reader.i32), ("rank", Reader.i32),
        ("crown", Reader.i32), ("first_win_dust", Reader.i32),
        ("first_win_rank", Reader.i32),
        ("characters", lambda r: r.objects(lambda: _card(r))),
        ("treasures", lambda r: r.objects(lambda: _card(r))),
    ]),
    20: ("UpdateLocked", [("locked", Reader.boolean)]),
    21: ("UpdateCard", [("card", _card)]),
    23: ("PlayFX", [
        ("source", Reader.guid), ("content", Reader.string),
        ("targets", lambda r: r.nullable(lambda: r.array(r.guid))),
    ]),
    24: ("UpdateTurnTimer", [
        ("seconds", Reader.i32), ("enabled", Reader.boolean),
        ("timestamp", Reader.f32),
    ]),
    25: ("Emote", [("player", Reader.string), ("emote", Reader.string)]),
    26: ("EnterBrawlPhase", [
        ("first", lambda r: r.nullable(lambda: _player(r))),
        ("second", lambda r: r.nullable(lambda: _player(r))),
    ]),
    27: ("Death", [("card", Reader.guid)]),
    28: ("Attack", [
        ("attacker", Reader.guid), ("defender", Reader.guid),
        ("type", lambda r: AttackType(r.u8())), ("intensity", Reader.u8),
    ]),
    29: ("DealDamage", [
        ("target", Reader.guid), ("source", Reader.guid), ("amount", Reader.i32),
    ]),
    33: ("BrawlComplete", [
        ("draw", Reader.boolean), ("damage", Reader.i32),
        ("winner", Reader.string), ("loser", Reader.string),
    ]),
    34: ("PlayVO", [("content", Reader.string)]),
    # Follows every EnterBrawlPhase, always 0 so far. Meaning unknown.
    35: ("Unknown35", [("value", Reader.i32)]),
}  # fmt: skip


@dataclass(frozen=True)
class Message:
    name: str
    fields: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.fields[key]


def read_action(r: Reader) -> Message:
    kind, _timestamp = struct.unpack("<HQ", r.take(10))
    if kind not in _ACTIONS:
        raise ProtocolError(f"unknown action type {kind}")
    name, layout = _ACTIONS[kind]
    return Message(name, {key: read(r) for key, read in layout})


def decode_named(body: bytes) -> tuple[bool, Message]:
    """Decode a named message; returns (is a server action, message)."""
    r = Reader(body)
    digest = struct.unpack("<Q", r.take(8))[0]
    name = NAMES.get(digest)
    if name is None:
        raise ProtocolError(f"unknown message hash {digest:#x}")
    if name in SAID_BY_SERVER:
        message = read_action(r)
    else:
        r.take(8)  # always zero
        fields: dict[str, Any] = {}
        if name in ("MoveCard", "CastSpell"):
            fields = read_action(r).fields
        elif name == "SellCard":
            fields = {"card": r.guid()}
        elif name == "Lock":
            fields = {"locked": r.boolean()}
        elif name == "SelectChoice":
            fields = {"card": r.guid(), "flag": r.boolean()}
        elif name == "ConfirmChoice":
            fields = {
                "card": r.guid(), "replaced": r.guid(),
                "skip": r.boolean(), "flag": r.boolean(),
            }  # fmt: skip
        message = Message(name, fields)
    r.finish()
    return name in SAID_BY_SERVER, message


def move_card(card: str, zone: Zone, slot: int) -> bytes:
    """Buy (shop to board), play (hand to board) or reposition."""
    body = bytes.fromhex(card) + struct.pack("<Bi", zone, slot)
    return _client("MoveCard", struct.pack("<HQ", 13, 0) + body)


def cast_spell(card: str, target: str = NO_GUID) -> bytes:
    body = bytes.fromhex(card) + bytes.fromhex(target)
    return _client("CastSpell", struct.pack("<HQ", 14, 0) + body)


def sell_card(card: str) -> bytes:
    return _client("SellCard", bytes.fromhex(card))


def lock(locked: bool) -> bytes:
    return _client("Lock", bytes([locked]))


def roll() -> bytes:
    return _client("Roll")


def brawl() -> bytes:
    """End the shop turn."""
    return _client("Brawl")


def concede() -> bytes:
    return _client("Concede")


def select_choice(card: str) -> bytes:
    return _client("SelectChoice", bytes.fromhex(card) + bytes(1))


def confirm_choice(card: str, replaced: str = NO_GUID) -> bytes:
    """Take a card, naming the treasure it replaces when the slots are full."""
    body = bytes.fromhex(card) + bytes.fromhex(replaced) + bytes(2)
    return _client("ConfirmChoice", body)


def skip_choice() -> bytes:
    return _client("ConfirmChoice", bytes(32) + b"\1\0")


def _client(name: str, payload: bytes = b"") -> bytes:
    return netcode.build_named(name, bytes(8) + payload)
