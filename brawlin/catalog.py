"""Extract the card catalog from the game's sharedassets1.assets.

Records are SBB.CardData.Models.CardParams, serialized back to back in field
order, so no Unity tooling is needed. `uuid` is the template id on the wire.
"""

import csv
import json
import re
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

CARD_TYPES = ("Character", "Spell", "Treasure", "Hero", "Quest")
SUBTYPES = {
    0: "Animal", 1: "Monster", 2: "Mage", 3: "Dragon", 4: "Fairy", 5: "Dwarf",
    6: "Treant", 7: "Egg", 8: "Musician", 9: "Puff", 10: "Royal", 11: "Good",
    12: "Evil", 13: "BrawlSpell", 14: "DamageSpell", 15: "RandomSpell",
    16: "BeneficialSpell", 17: "Elemental", 18: "God", 19: "Fanatic",
    20: "Ghost", 21: "Vessel", 22: "Hunter", 23: "Candy", 24: "Toy",
    32766: "Neutral", 32767: "None",
}  # fmt: skip
KEYWORDS = (
    "Ambush", "DoubleDamage", "Flying", "Ranged", "LastBreath", "Quest",
    "Support", "Slay", "XP", "Boo", "Elusive", "Scattershot", "Invulnerable",
    "Doublestrike", "Frozen", "Hunter", "Reach",
)  # fmt: skip


@dataclass(frozen=True)
class CardParams:
    uuid: int
    id: str
    name: str
    other_version: str
    art: str
    goldens_with: str
    cost: int
    type: str
    subtypes: list[str]
    attack: int
    health: int
    text: str
    keywords: list[str]
    unique: bool
    in_pool: bool
    in_build: bool
    level: int
    bot_slot: int
    in_bot_pool: bool
    sets: list[int]
    banned: list[str]
    golden: bool


BLANK_SIZE = 88


class _Bad(ValueError):
    pass


class _Unity:
    def __init__(self, data: bytes, offset: int):
        self.data, self.offset = data, offset

    def _align(self) -> None:
        self.offset = self.offset + 3 & ~3

    def i32(self) -> int:
        if self.offset + 4 > len(self.data):
            raise _Bad("end of data")
        self.offset += 4
        return struct.unpack_from("<i", self.data, self.offset - 4)[0]

    def boolean(self) -> bool:
        value = self.i32()
        if value not in (0, 1):
            raise _Bad("bool")
        return bool(value)

    def _count(self, limit: int) -> int:
        count = self.i32()
        if not 0 <= count <= limit:
            raise _Bad("count")
        return count

    def string(self) -> str:
        size = self._count(4096)
        raw = self.data[self.offset : self.offset + size]
        self.offset += size
        self._align()
        try:
            return raw.decode()
        except UnicodeDecodeError as error:
            raise _Bad("string") from error

    def ints(self, code: str) -> list[int]:
        count = self._count(64)
        values = list(struct.unpack_from(f"<{count}{code}", self.data, self.offset))
        self.offset += struct.calcsize(code) * count
        self._align()
        return values

    def strings(self) -> list[str]:
        return [self.string() for _ in range(self._count(256))]


def _record(r: _Unity) -> CardParams:
    uuid, card_id = r.i32(), r.string()
    if not card_id.isprintable():
        raise _Bad("id")
    names = [r.string() for _ in range(4)]
    cost, kind = r.i32(), r.i32()
    subtypes = r.ints("h")
    attack, health, text = r.i32(), r.i32(), r.string()
    keywords = r.ints("h")
    try:
        return CardParams(
            uuid, card_id, *names, cost, CARD_TYPES[kind],
            [SUBTYPES[s] for s in subtypes], attack, health, text,
            [KEYWORDS[k] for k in keywords],
            r.boolean(), r.boolean(), r.boolean(), r.i32(), r.i32(), r.boolean(),
            r.ints("i"), r.strings(), r.boolean(),
        )  # fmt: skip
    except (IndexError, KeyError) as error:
        raise _Bad("enum") from error


def extract(path: str | Path) -> list[CardParams]:
    """Find the card list: a count followed by exactly that many records."""
    data = Path(path).read_bytes()
    for match in re.finditer(rb"SBB_[A-Z]+_", data):
        # uuid and string length come first; the list opens with a blank record.
        start = match.start() - 8 - BLANK_SIZE
        if start < 4:
            continue
        count = struct.unpack_from("<i", data, start - 4)[0]
        if not 100 <= count <= 10_000:
            continue
        reader = _Unity(data, start)
        try:
            cards = [_record(reader) for _ in range(count)]
        except _Bad:
            continue
        return [card for card in cards if card.id]  # drop blank placeholders
    raise ValueError(f"no card list found in {path}")


def save(cards: list[CardParams], folder: str | Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows = [asdict(card) for card in cards]
    (folder / "cards.json").write_text(
        json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    with open(folder / "cards.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: "|".join(map(str, v)) if isinstance(v, list) else v
                 for k, v in row.items()}
            )  # fmt: skip


def load(path: str | Path) -> dict[int, CardParams]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return {row["uuid"]: CardParams(**row) for row in rows}
