"""A tiny game with the real one's rules for shopping, but made-up fights.

It checks every command and writes down illegal ones instead of answering.
"""

import random
import struct
import time

from brawlin.catalog import CardParams
from brawlin.protocol import NO_GUID, Zone
from tests.fake_server import action

ME = "me"
SPACES = [(Zone.CHARACTER, s) for s in range(7)] + [(Zone.HAND, s) for s in range(4)]


def params(uuid, name, kind, cost=2):
    return CardParams(
        uuid, name, name, "", "", "", cost, kind, [], 1, 1, "", [], False, True,
        True, 2, 0, True, [], [], False,
    )  # fmt: skip


CATALOG = {
    p.uuid: p
    for p in (
        params(1, "Pig", "Character"), params(2, "Tree", "Character", 3),
        params(10, "Plain Spell", "Spell", 1), params(11, "Aimed Spell", "Spell", 0),
        params(20, "Hat", "Treasure"), params(21, "Coin", "Treasure"),
        params(30, "Good Hero", "Hero"), params(31, "Unowned Hero", "Hero"),
    )
}  # fmt: skip


def text(value):
    return struct.pack("<i", len(value)) + value.encode("utf-16-le")


def encode_card(card, zone, slot, movable, targets=None):
    guid = bytes.fromhex(card["id"])
    data = guid + struct.pack("<i", card["template"]) + b"\1"
    data += bytes([0, 0, 0, movable, 0, 0, zone])
    data += struct.pack("<6i", slot, CATALOG[card["template"]].cost, 1, 1, 0, 0)
    data += b"\1\1"  # no overrides
    if targets is None:
        data += b"\1"
    else:
        data += b"\0" + struct.pack("<i", len(targets))
        data += b"".join(bytes.fromhex(t) for t in targets)
    return data + guid + text(ME) + text("") * 3


def objects(items):
    return struct.pack("<i", len(items)) + b"".join(b"\0" + item for item in items)


class FakeGame:
    def __init__(self, rounds=6, seed=1, ignore=(), session="session", away=False,
                 timer=None, opponent="bot-1", fight=0.0, others=0.0):
        self.rounds, self.ignore, self.session = rounds, ignore, session
        self.timer = timer  # whole seconds that a turn takes, as with people
        self.opponent = opponent
        self.fight = fight  # seconds that a fight takes, with a timer
        self.others = others  # seconds until the other people have a hero as well
        self.begins = None  # when that is
        self.ends = self.opens = None  # when this turn does, and the next shop
        self.opened = []  # when each shop did
        self.asked = []  # (round, seconds left) of every command, with a timer
        self.away = away  # the round ends while the player is disconnected
        self.rng = random.Random(seed)
        self.illegal, self.kinds = [], set()
        self.finished = self.left = False
        self.round, self.gold, self.locked = 0, 0, False
        self.table = {}  # (zone, slot) -> card
        self.choices, self.selected = [], None
        self.heroes = [self.new(30), self.new(31)]
        self.hero = None

    def new(self, template):
        return {"id": self.rng.randbytes(16).hex(), "template": template}

    # What the server says

    def player(self):
        data = struct.pack("<8ih", 40, self.gold, 0, 3, 2, 1, 0, 0, 11)
        data += text(ME) + text("Me")
        if self.hero is None:
            return data + b"\0"
        return data + b"\1" + bytes.fromhex(self.hero["id"]) + struct.pack("<i", 30)

    def shown(self, spot):
        card, (zone, slot) = self.table[spot], spot
        movable, targets = True, None
        if card["template"] == 11:
            targets = [c["id"] for (z, _), c in self.table.items() if z == 1]
        if zone == Zone.SHOP:
            movable = CATALOG[card["template"]].cost <= self.gold
            if card["template"] < 10:
                movable = movable and any(s not in self.table for s in SPACES)
        return encode_card(card, zone, slot, movable, targets)

    def refresh(self):
        return [action(21, self.shown(spot)) for spot in self.table]

    def start(self):
        choices = [
            encode_card(h, Zone.NONE, 0, False) + bytes([h["template"] == 30])
            + objects([])
            for h in self.heroes
        ]  # fmt: skip
        return [
            action(1, text(self.session) + text("build") + text("ip") + text("db")),
            action(17),
            action(4, text("Choose Your Hero") + b"\0" + objects(choices)),
        ]

    def shop_phase(self):
        self.round += 1
        self.gold = min(self.round + 2, 9)
        out = []
        if not self.locked:
            self.fill()
        self.locked = False
        out += self.present_shop()
        if self.round > 1:
            out.append(self.discover())
        self.opened.append(time.perf_counter())
        if self.timer is not None:
            self.ends = self.opened[-1] + self.timer
            out.append(self.time(self.timer))
        return out

    @staticmethod
    def time(seconds):
        return action(24, struct.pack("<i?f", seconds, True, 0.0))

    def tick(self):
        """What happens without anyone asking: the time is up, or the fight over."""
        now, out = time.perf_counter(), []
        if self.begins is not None and now >= self.begins:
            self.begins = None
            return self.shop_phase()
        if self.ends is not None and now >= self.ends:
            self.ends, self.opens, self.choices = None, now + self.fight, []
            out = [self.time(0), action(26, b"\0" + self.player() + b"\1")]
        if self.opens is not None and now >= self.opens:
            self.opens = None
            out += self.after_fight()
        return out

    def after_fight(self):
        out = [action(33, b"\1" + bytes(4) + text("") * 2)]
        if self.round < self.rounds:
            return out + self.shop_phase()
        self.finished = True
        return [*out, self.results()]

    def present_shop(self):
        head = self.player() + text(self.opponent) + struct.pack("<2i", self.round, 3)
        return [action(18, head), *(action(11, self.shown(s)) for s in self.table)]

    def rejoin(self):
        """Everything again, as in the one recording of a real rejoin."""
        if self.hero is None:
            return self.start()
        info = action(1, text(self.session) + text("build") + text("ip") + text("db"))
        out = [info, action(2, self.player())]
        if self.finished:
            return [*out, self.results()]
        if self.away:  # the game went on without us
            self.choices = []
            return out + self.shop_phase()
        out += self.present_shop()
        if self.ends is not None:
            out.append(self.time(self.timer))  # the whole time, to be mean
        return [*out, self.offer()] if self.choices else out

    def fill(self):
        for spot in [s for s in self.table if s[0] == Zone.SHOP]:
            del self.table[spot]
        for slot in range(5):
            self.table[Zone.SHOP, slot] = self.new(self.rng.choice((1, 2)))
        self.table[Zone.SHOP, 5] = self.new(self.rng.choice((10, 11)))

    def treasures(self):
        return {s: c for s, c in self.table.items() if s[0] == Zone.TREASURE}

    def discover(self):
        self.choices = [self.new(20), self.new(21)]
        return self.offer()

    def offer(self):
        old = self.treasures() if len(self.treasures()) == 3 else {}
        cards = [encode_card(c, Zone.TREASURE, 0, False) for c in self.choices]
        olds = [encode_card(c, *spot, False) for spot, c in old.items()]
        body = text("Choose a Treasure") + b"\1" + struct.pack("<i", 2)
        return action(3, body + objects(cards) + objects(olds))

    def pay(self, change):
        self.gold += change
        return action(5, text(ME) + struct.pack("<i", change))

    @staticmethod
    def moved(card, spot):
        return action(13, bytes.fromhex(card["id"]) + struct.pack("<Bi", *spot))

    @staticmethod
    def removed(card):
        return action(12, bytes.fromhex(card["id"]))

    # What the player asks for

    def command(self, message):
        self.kinds.add(message.name)
        if self.ends is not None:
            self.asked.append((self.round, self.ends - time.perf_counter()))
        if message.name in self.ignore:
            return []
        answer = getattr(self, f"on_{message.name.lower()}")(message)
        if answer is None:
            self.illegal.append((self.round, message))
            return []
        return answer

    def spot(self, guid):
        return next((s for s, c in self.table.items() if c["id"] == guid), None)

    def shopping(self):
        fighting = self.timer is not None and self.ends is None
        return self.hero and not self.choices and not self.finished and not fighting

    def on_selectchoice(self, message):
        options = self.choices if self.hero else self.heroes[:1]
        if message["card"] not in [c["id"] for c in options]:
            return None
        self.selected = message["card"]
        return []

    def on_confirmchoice(self, message):
        if self.hero is None:
            if message["skip"] or message["card"] != self.heroes[0]["id"]:
                return None
            self.hero = self.heroes[0]
            if self.others:
                self.begins = time.perf_counter() + self.others
                return []
            return self.shop_phase()
        if not self.choices:
            return None
        if message["skip"]:
            self.kinds.add("skip")
            self.choices = []
            return [self.pay(2), *self.refresh()]
        card = next((c for c in self.choices if c["id"] == message["card"]), None)
        if card is None or self.selected != card["id"]:
            return None
        held, out = self.treasures(), []
        free = [s for s in range(3) if (Zone.TREASURE, s) not in held]
        if free:
            if message["replaced"] != NO_GUID:
                return None
            spot = (Zone.TREASURE, free[0])
        else:
            spot = self.spot(message["replaced"])
            if spot not in held:
                return None
            self.kinds.add("replace")
            out.append(self.removed(self.table[spot]))
            out.append(self.pay(2))  # some treasures do this on the way out
        self.table[spot] = card
        self.choices = []
        return [*out, action(11, self.shown(spot)), *self.refresh()]

    def on_movecard(self, message):
        source, goal = self.spot(message["card"]), (message["zone"], message["slot"])
        if not self.shopping() or source is None or goal not in SPACES:
            return None
        if source[0] not in (Zone.SHOP, Zone.CHARACTER, Zone.HAND) or source == goal:
            return None
        if source[0] == Zone.CHARACTER and goal[0] == Zone.HAND and goal in self.table:
            return None
        card, out = self.table[source], []
        free = [s for s in SPACES if s not in self.table]
        if source[0] == Zone.SHOP:
            cost = CATALOG[card["template"]].cost
            if card["template"] >= 10 or cost > self.gold or not free:
                return None
            out.append(self.pay(-cost))
        del self.table[source]
        out.append(self.moved(card, goal))
        if goal in self.table:
            pushed = self.table[goal]
            away = free[0] if source[0] == Zone.SHOP else source
            self.table[away] = pushed
            out.append(self.moved(pushed, away))
        self.table[goal] = card
        return out + self.refresh()

    def on_castspell(self, message):
        spot = self.spot(message["card"])
        if not self.shopping() or spot is None or spot[0] != Zone.SHOP:
            return None
        card, target = self.table[spot], message["target"]
        cost = CATALOG[card["template"]].cost
        aimed = card["template"] == 11
        aim = self.spot(target)
        valid = aim is not None and aim[0] == Zone.CHARACTER if aimed else (
            card["template"] == 10 and target == NO_GUID
        )  # fmt: skip
        if not valid or cost > self.gold:
            return None
        del self.table[spot]
        guids = bytes.fromhex(card["id"]) + bytes.fromhex(target)
        gone = self.moved(card, (Zone.SPELL, 0))
        return [self.pay(-cost), action(14, guids), gone, *self.refresh()]

    def on_sellcard(self, message):
        spot = self.spot(message["card"])
        if not self.shopping() or not spot:
            return None
        if spot[0] not in (Zone.CHARACTER, Zone.HAND):
            return None
        card = self.table.pop(spot)
        return [self.removed(card), self.pay(1), *self.refresh()]

    def on_roll(self, message):
        if not self.shopping() or self.gold < 1:
            return None
        old = [self.removed(c) for s, c in self.table.items() if s[0] == Zone.SHOP]
        self.fill()
        paid = self.pay(-1)
        new = [self.shown(s) for s in self.table if s[0] == Zone.SHOP]
        return [paid, action(10), *old, *(action(11, c) for c in new)]

    def on_lock(self, message):
        if not self.shopping() or message["locked"] == self.locked:
            return None
        self.locked = message["locked"]
        return [action(20, bytes([self.locked]))]

    def on_brawl(self, message):
        if not self.shopping() or self.timer is not None:  # then the time ends it
            return None
        return [action(26, b"\0" + self.player() + b"\1"), *self.after_fight()]

    def results(self):
        rewards = struct.pack("<7i", 0, 4, 0, 0, 0, 0, 0)
        return action(19, self.player() + rewards + objects([]) * 2)

    def on_concede(self, message):
        self.left = True
        return []
