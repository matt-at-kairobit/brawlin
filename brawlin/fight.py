"""Fights, played out in memory: no server and no waiting.

    cards = Cards(catalog)        # once, for any number of fights
    fight = Fight(cards, ours, theirs, random.Random(1))
    result = fight.run()          # winner 0 or 1, or None for a draw

Each Side holds copies of the characters as the server shows them when the fight
starts, so with the bonuses they have then. The rules were worked out from recorded
fights: see docs/fight.md. What the cards do is in abilities.py. `unknown` names the
cards on a side that the engine ignores although they matter in a fight.
"""

import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from . import abilities
from .catalog import SUBTYPES, CardParams
from .protocol import Card

FRONT, BACK = range(4), range(4, 7)
SLOTS = 7
IN_FRONT = {4: (0, 1), 5: (1, 2), 6: (2, 3)}  # whom a slot in the back supports
BEHIND = {0: (4,), 1: (4, 5), 2: (5, 6), 3: (6,)}
SURVIVOR, GOLDEN_SURVIVOR = 1, 3  # damage to the loser, besides the winner's level
MAX_ATTACKS = 400  # two sides that never kill each other


class Cards:
    """The catalog, sorted for looking up what a fight can bring in."""

    def __init__(self, catalog: dict[int, CardParams]):
        self.plain: dict[str, list[CardParams]] = defaultdict(list)
        characters = [p for p in catalog.values() if p.type == "Character"]
        for params in characters:
            if not params.golden:
                self.plain[params.name].append(params)
        names = {p.name for p in characters if p.in_pool}
        self.pool = {
            golden: [p for p in characters if p.name in names and p.golden == golden]
            for golden in (False, True)
        }


@dataclass(eq=False)
class Fighter:
    params: CardParams
    attack: int
    health: int
    slot: int
    tribes: frozenset[str]
    side: "Side" = None
    bonus: tuple[int, int] = (0, 0)  # the part others give for as long as they live
    dead: bool = False
    starter: bool = True  # not summoned
    full: int = 0  # health without damage
    quest: int = 0  # what is left to do, 0 without a quest
    became: CardParams | None = None  # for good (Polywoggle)
    reborn: bool = False  # the same, but it was too dead for this fight
    broken: bool = False  # gone for good (Humpty Dumpty)
    gained: tuple[int, int] = (0, 0)  # what lasts after the fight
    root: "Fighter" = None  # whom it was at the start, if something changed it

    def __post_init__(self):
        self.full = self.full or self.health
        self.root = self.root or self

    @property
    def name(self) -> str:
        return self.params.name

    @property
    def golden(self) -> bool:
        return self.params.golden

    @property
    def remains(self) -> tuple[int, int]:
        """Attack and health for a copy of the dead: without what others gave it for
        being on the same board."""
        return self.attack - self.bonus[0], self.full - self.bonus[1]

    @property
    def copies(self) -> int:
        """How many times an ability counts."""
        return 2 if self.golden else 1

    def has(self, keyword: str) -> bool:
        return keyword in self.params.keywords

    def is_a(self, tribe: str | None) -> bool:
        return tribe is None or tribe in self.tribes

    @classmethod
    def of(cls, card: Card, catalog: dict[int, CardParams]) -> "Fighter":
        params = catalog[card.template]
        changed = card.subtypes  # set when something changed the card's tribes
        tribes = params.subtypes if changed is None else map(SUBTYPES.get, changed)
        tribes = frozenset(tribes)
        quest = card.counter
        return cls(params, card.attack, card.health, card.slot, tribes, quest=quest)


@dataclass
class Spoils:
    """What a fight brings for the rounds after, besides what the fighters gain."""

    gold: int = 0
    offers: int = 0  # Feasting Dragon: attack and health for new characters
    monsters: int = 0  # The Chupacabra: attack for Monsters everywhere
    puffs: int = 0  # attack and health for Puff Puffs everywhere
    discount: int = 0  # Aon: on spells in the next round
    lucky: int = 0  # Lucky: how often to make a character in the next shop cheaper
    recruits: list[bool] = field(default_factory=list)  # Ogre Princess: our level or any
    first_dead: Fighter | None = None


@dataclass(eq=False)
class Side:
    fighters: list[Fighter]
    level: int = 2
    treasures: list[CardParams] = field(default_factory=list)
    spells: list[CardParams] = field(default_factory=list)
    hero: CardParams | None = None
    hand: list[Fighter] = field(default_factory=list)  # for Time Flies and Mordred
    monsters: int = 0  # attack The Chupacabra gave to all Monsters before this fight
    royals: int = 0  # upgraded so far, for Mihri

    def __post_init__(self):
        self.board: dict[int, Fighter] = {f.slot: f for f in self.fighters}
        self.dead: list[Fighter] = []
        self.fallen = 0
        self.spoils = Spoils()
        self.summoned = 0
        self.last: tuple[int, Fighter | None] = (-1, None)  # who attacked last
        self.started_with = len(self.fighters)
        self.angels = False, False  # what Fallen Angel gives: attack, health
        self.used: set[str] = set()  # what works once in a fight
        self.everyone: set[str] = set()  # tribes that all characters belong to
        if self.is_hero("Beauty"):  # what helps Evil characters helps the Good
            self.everyone |= {"Good", "Evil"}
        if self.count("The World Tree"):
            self.everyone |= set(SUBTYPES.values())
        for fighter in self.fighters:
            fighter.tribes |= self.everyone
        for fighter in self.fighters:
            fighter.side = self

    def alive(self, slots: Iterable[int] = range(SLOTS)) -> list[Fighter]:
        return [self.board[slot] for slot in slots if slot in self.board]

    def count(self, treasure: str) -> int:
        """How often a treasure works: twice with Mimic, for example."""
        total = 0
        for params in self.treasures:
            if params.name == treasure:
                total += self.times(params)
        return total

    def times(self, params: CardParams) -> int:
        times = 1 + any(t.name == "Mimic" for t in self.treasures if t is not params)
        if self.hero and self.hero.name == "Celestial Tiger" and params.level <= 3:
            times *= 2
        return times

    def is_hero(self, name: str) -> bool:
        return self.hero is not None and self.hero.name == name


@dataclass(frozen=True)
class Result:
    winner: int | None
    damage: int  # to the loser
    attacks: int


class Fight:
    def __init__(
        self,
        cards: Cards,
        ours: Side,
        theirs: Side,
        rng: random.Random | None = None,
    ):
        self.cards = cards
        self.sides = (ours, theirs)
        self.rng = rng or random.Random()
        self.attacks = 0
        for side in self.sides:
            side.angels = tuple(
                sum(f.is_a(tribe) for f in side.alive()) >= 3
                for tribe in ("Evil", "Good")
            )
            for fighter in side.alive():
                fighter.bonus = abilities.bonus(self, fighter)
                abilities.grown(fighter)

    # What chance decides. A replay of a recorded fight overrides these.

    def pick(self, why: str, source: object, options: Sequence):
        return self.rng.choice(options)

    def about_to_hit(self, attacker: Fighter, target: Fighter) -> None:
        """Called before every blow, for whoever watches the fight."""

    def joined(self, new: Fighter) -> None:
        """Called for every character that was not there before."""

    # The course of a fight

    def run(self) -> Result:
        self.start()
        while not self.over() and self.attacks < MAX_ATTACKS:
            if not self.turn():
                break
        return self.result()

    def start(self) -> None:
        """Decide who goes first and do what happens before the first attack."""
        first = [abilities.goes_first(side) for side in self.sides]
        if first[0] != first[1]:
            self.active = first.index(True)
        else:
            self.active = self.pick("first", None, (0, 1))
        order = self.sides[self.active], self.sides[1 - self.active]
        abilities.start(self, order)

    def turn(self) -> bool:
        """One attack by the side whose turn it is; False if nobody can attack."""
        for _ in self.sides:
            side = self.sides[self.active]
            self.active = 1 - self.active
            if attacker := self.next_attacker(side):
                side.last = attacker.slot, attacker
                self.attack(attacker)
                return True
        return False

    def over(self) -> bool:
        return not all(side.board for side in self.sides)

    def result(self) -> Result:
        left = [side.alive() for side in self.sides]
        if all(left) or not any(left):
            return Result(None, 0, self.attacks)
        winner = 0 if left[0] else 1
        points = sum(GOLDEN_SURVIVOR if f.golden else SURVIVOR for f in left[winner])
        return Result(winner, self.sides[winner].level + points, self.attacks)

    def other(self, side: Side) -> Side:
        return self.sides[side is self.sides[0]]

    def next_attacker(self, side: Side) -> Fighter | None:
        """In order of position, from the last one on. Without attack, they pass."""
        able = [f for f in side.alive() if f.attack > 0]
        slot, last = side.last
        later = [f for f in able if f.slot > slot or (f.slot == slot and f is not last)]
        return next(iter(later or able), None)

    def attack(self, attacker: Fighter, enemies: Side | None = None) -> None:
        """Cupid can make a character attack its own side."""
        enemies = enemies or self.other(attacker.side)
        rows = (BACK, FRONT) if attacker.has("Flying") else (FRONT, BACK)
        rows = ([f for f in enemies.alive(row) if f is not attacker] for row in rows)
        targets = next(filter(None, rows), None)
        if not targets:
            return
        self.attacks += 1
        target = self.pick("target", attacker, targets)
        target = abilities.before_attack(self, attacker, target)
        self.about_to_hit(attacker, target)
        blows = [(target, attacker.attack, attacker)]
        if attacker.name == "Doombreath" and target.slot in BEHIND:
            behind = enemies.alive(BEHIND[target.slot])
            blows += [(other, attacker.attack, attacker) for other in behind]
        if not attacker.has("Ranged"):
            blows.append((attacker, target.attack, target))
        before = target.health
        hurt = [f for f, amount, _ in blows if self.damage(f, amount, attacker)]
        for _, amount, source in blows:
            abilities.dealt(source, amount)
        if attacker.name == "Cupid" and 0 < target.health < before:  # not if shielded
            self.attack(target, target.side)
        self.settle(hurt, attacker, target)
        abilities.after_attack(self, attacker)

    # Changes to the board

    def damage(self, fighter: Fighter, amount: int, attacker=None) -> bool:
        """Take health away. Deaths come later, in settle."""
        if fighter.dead or amount <= 0:
            return False
        if not abilities.shielded(fighter, attacker):
            fighter.health -= amount
        return True  # surviving counts even when shielded

    def settle(self, hurt: Iterable[Fighter] = (), attacker=None, target=None) -> None:
        """React to damage: who survived, who died, and what follows from that."""
        for fighter in hurt:
            if fighter.health > 0 and not fighter.dead:
                abilities.survived(self, fighter)
        slain = attacker is not None and target.health <= 0
        leader = target  # the one attacked goes first
        if attacker and attacker.side is target.side:  # because Cupid attacked it
            leader = attacker
        first = True
        while dying := [
            f for side in self.sides for f in side.alive() if f.health <= 0
        ]:
            if first and leader in dying:
                dying.sort(key=lambda f: f is not leader)
            for fighter in dying:
                fighter.dead = True
                del fighter.side.board[fighter.slot]
                fighter.side.dead.append(fighter)
                fighter.side.fallen += 1
            self.refresh()
            if first and slain:
                abilities.slew(self, attacker, target)
            first = False
            for fighter in dying:
                abilities.died(self, fighter)
        if slain:
            abilities.avenge(self, target)

    def give(
        self, fighter: Fighter, attack: int, health: int, lasting: bool = False
    ) -> None:
        """A bonus that stays for the rest of the fight, or for good. The dead get it
        too, which counts for what they leave behind."""
        attack, health = abilities.doubled(fighter, attack, health)
        fighter.attack = max(fighter.attack + attack, 0)
        fighter.health += health
        fighter.full += health
        if lasting:
            root = fighter.root
            root.gained = root.gained[0] + attack, root.gained[1] + health
        abilities.grown(fighter)
        abilities.echo(fighter, attack, health)
        self.refresh()

    def refresh(self) -> None:
        """Bring bonuses up to date with who is alive and where."""
        for side in self.sides:
            for fighter in side.alive():
                new = abilities.bonus(self, fighter)
                attack, health = (n - o for n, o in zip(new, fighter.bonus))
                if not (attack or health):
                    continue
                fighter.bonus = new
                fighter.attack = max(fighter.attack + attack, 0)
                fighter.full += health
                abilities.grown(fighter)
                abilities.echo(fighter, attack, health)
                if health > 0:
                    fighter.health += health
                elif fighter.health > 0:  # losing a bonus does not kill
                    fighter.health = max(min(fighter.health, fighter.full), 1)

    def summon(self, side: Side, params: CardParams, slot: int, stats=None):
        """Put a new character on the board, at this slot or near it."""
        free = next((s for s in near(slot) if s not in side.board), None)
        if free is None:
            return None
        attack, health = stats or (params.attack, params.health)
        tribes = frozenset(params.subtypes) | side.everyone
        new = Fighter(params, attack, health, free, tribes)
        new.side, new.starter = side, False
        side.board[free] = new
        side.summoned += 1
        self.joined(new)
        if new.is_a("Monster") and (more := side.monsters + side.spoils.monsters):
            self.give(new, more, 0)  # also those that come back
        self.refresh()
        abilities.summoned(self, new)
        return new

    def transform(
        self, old: Fighter, params: CardParams, stats=None, bonus=(0, 0)
    ) -> Fighter:
        """Replace a character. The new one starts afresh."""
        attack, health = stats or (params.attack, params.health)
        tribes = frozenset(params.subtypes) | old.side.everyone
        new = Fighter(params, attack, health, old.slot, tribes, old.side)
        new.root, new.bonus = old.root, bonus
        old.dead = True
        old.side.board[old.slot] = new
        if old.side.last[1] is old:
            old.side.last = old.slot, new
        self.joined(new)
        self.refresh()
        return new


def near(slot: int) -> list[int]:
    """Where a summoned character goes: this slot, to its right, to its left, then
    the other row."""
    row, other = (FRONT, BACK) if slot in FRONT else (BACK, FRONT)
    beside = slot + 4 if slot in FRONT else slot - 3
    return [*_around(slot, row, [slot]), *_around(min(beside, other[-1]), other, [])]


def _around(slot: int, row: range, first: list[int]) -> list[int]:
    if first:
        right = [s for s in row if s > slot]
        return [slot, *right, *(s for s in reversed(row) if s < slot)]
    return [*(s for s in reversed(row) if s <= slot), *(s for s in row if s > slot)]


def unknown(side: Side) -> set[str]:
    """Cards on this side that do something in a fight that we do not play out."""
    cards = [f.params for f in side.fighters] + side.treasures + side.spells
    if side.hero:
        cards.append(side.hero)
    return {params.name for params in cards if not abilities.covered(params)}
