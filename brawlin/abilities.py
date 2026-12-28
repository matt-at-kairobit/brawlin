"""What each card does in a fight, by name. See fight.py for the rules around it.

Constant bonuses ("Your other Good characters have +2/+2") and Support are read from
the card's text. Everything else is written out here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from .catalog import CardParams
from .evaluate import aura, support

if TYPE_CHECKING:
    from .fight import Fight, Fighter, Side

FRONT_ROW = 4
SUPPORTS = {0: (4,), 1: (4, 5), 2: (5, 6), 3: (6,)}  # who stands behind each slot
SHEEP, CAT, PIG, BIG_PIG, STATUE = "Sheep", "Cat", "Pig", "Big Pig", "Statue"

# Cards whose text is about the shop, or already shows in the stats at the start.
NOT_IN_FIGHTS = {
    # Characters
    "Cinder-Ella", "Brave Princess", "Ogre Princess", "Wizard's Familiar", "Prized Pig",
    "Blind Mouse", "Crafty", "Golden Chicken", "Humpty Dumpty", "The Nutcracker",
    "Happy Little Tree", "Hercules", "Feasting Dragon", "Kitty Cutpurse", "Greedy",
    "Gingerbread Knight", "Lucky", "Sleeping Princess", "Spell Weaver",
    "Princess Wight", "Aon", "Lonely Prince", "Scion of the Storm", "Amy",
    "Nian, Sea Terror", "Baby Dragon", "Sherwood Sureshot", "Hungry Hungry Hippocampus",
    "Shoulder Faeries",
    # Treasures
    "Sky Castle", "Merlin's Hat", "Gloves of Thieving", "Treasure Map", "Crystal Ball",
    "Coin of Charon", "Fancy Pants", "Spinning Wheel", "Skip's Skipping Stone", "Mimic",
    "Fool's Gold", "Magic Runes", "Ring of Regeneration", "Locked Chest",
    "Dark Contract", "Big Book of Spells", "Forking Rod", "Staff of the Old Toad",
    "Monster Manual", "Krampus' Sleigh", "Hermes' Sandals", "Boiling Beaker",
    "Piggie Bank", "Fairy Tail", "Bounty Board", "Pandora's Box", "Secret Stash",
    "Black Prism", "The Holy Grail", "Embiggening Stone",
    "Hand of Midas", "Excalibur",
    # Spells
    "Free Roll", "Roll the Dice", "Forbidden Fruit", "Shrink Drink", "For Glory!",
    "Turkish Delight", "Wish Upon a Star", "Candy Cannon", "Sugar and Spice",
    "Blessing of Athena", "Shard of the Ice Queen", "Magic Research",
    "Hermes' Magic Beans", "Reckless Wager", "Luna's Grace", "Kidnap",
    "True Love's Kiss", "Witch's Brew", "Beauty's Influence", "It Was All a Dream",
    "Burning Palm", "Gingerbread Party", "Queen's Grace", "Wizard's Test",
    "Blaze of Glory", "Jekyll's Concoction", "Evil Twin", "Stoneskin", "Hi Ho!",
    "Masquerade Ball", "Expo-Natural Growth", "Gigantify", "The End", "Knighthood",
    "Healing Potion", "Potion of Heroism", "Mixawizzle", "Spinning Gold", "Lucky Coin",
    "Croc Bait", "Drink Me Potion", "Genie's Wish",
    "Fierceify", "Feed the Kraken", "Ride of the Valkyries",
    # Heroes
    "Merlin", "Hoard Dragon", "Skip, the Time Skipper", "Charon", "Xelhua",
    "The Sphinx", "Morgan le Fay", "Gwen", "Pied Piper", "Zippee the Zombee",
    "King Midas", "Goldilocks", "Wonder Waddle", "The Headless Horseman",
    "Pan's Shadow", "The Cursed King", "Apocalypse", "Loki", "Grandmother", "Puffy",
    "Sharebear", "Rumplestiltskin", "Phoenix Angel", "Peter Pants", "Mask",
    "Potion Master", "Celestial Tiger", "Snow Angel", "Mad Catter", "Sir Galahad",
    "Iggy",
}  # fmt: skip


# Bonuses that last for as long as whoever gives them


def _front(f: Fighter) -> bool:
    return f.slot < FRONT_ROW


def _back(f: Fighter) -> bool:
    return FRONT_ROW <= f.slot < 7


def _leader(f: Fighter) -> bool:
    return f.slot == 0


def _would_be(f: Fighter) -> int:
    """How many we start with, counting a character in the hand or shop too."""
    return f.side.started_with + (f.slot >= 7)


# Treasures and heroes: who gets the bonus, attack, health.
BONUSES = {
    "Noble Steed": (lambda f: f.has("Quest"), 1, 1),
    "Cloak of the Assassin": (lambda f: _slays(f), 3, 3),
    "Sting": (_leader, 10, 0),
    "Haunted Helm": (_leader, 0, 10),
    "Magic Sword +100": (_leader, 100, 0),
    "Tell Tale Quiver": (lambda f: f.has("Ranged") and _back(f), 3, 3),
    "Corrupted Heartwood": (lambda f: f.is_a("Animal") or f.is_a("Treant"), 1, 0),
    "Monkey's Paw": (lambda f: _would_be(f) < 7, 5, 5),
    "Shepherd's Sling": (lambda f: f.params.level <= 3, 1, 1),
    "Needle Nose Daggers": (lambda f: True, 2, 0),
    "The Singing Sword": (_front, 15, 0),
    "Easter Egg": (lambda f: f.golden, 3, 3),
    "Fairy Queen's Wand": (lambda f: True, 7, 7),
    "The Fates": (lambda f: f.golden, 3, 3),
    "Jack's Giant": (_front, 0, 2),
    "Trophy Hunter": (lambda f: f.has("LastBreath"), 2, 0),
}


def bonus(fight: Fight, f: Fighter) -> tuple[int, int]:
    """What others on the board, treasures and the hero give a character now."""
    side, attack, health = f.side, 0, 0

    def add(a: int, h: int, times: int = 1) -> None:
        nonlocal attack, health
        attack, health = attack + a * times, health + h * times

    for other in side.alive():
        found = aura(other.params.text)
        if found and found.helps(f) and other is not f:
            add(found.attack, found.health)
    if _front(f):
        everyone = side.count("Horn of Olympus")
        behind = (4, 5, 6) if everyone else SUPPORTS[f.slot]
        times = 1 + side.count("Evil Eye")
        times += f.copies if f.name == "Empress Pea" else 0
        for other in side.alive(behind):
            found = support(other.params.text)
            if found and found.helps(f):
                add(found.attack, found.health, times)
            pup = side.is_hero("Pup the Magic Dragon") and other.has("Support")
            if pup and (found is None or found.helps(f)):
                add(2, 1, times)
    for params in side.treasures:
        add(*_constant(params, f), side.times(params))
        if params.name == "Sword of Fire and Ice":
            add(6 * _back(f), 6 * _front(f), side.times(params))
    if f.name == "Crafty":
        add(2, 2, f.copies * len(side.treasures))
    if side.hero:
        add(*_constant(side.hero, f))
        if side.is_hero("Fallen Angel"):
            add(2 * side.angels[0], 2 * side.angels[1])
        if side.is_hero("Mihri, King Lion") and f.is_a("Royal"):
            add(side.royals, 2 * side.royals)
    if f.slot < 7:  # only on the board
        for each in fight.sides:
            add(5, 0, each.count("Eye of Ares"))
    return doubled(f, attack, health)


def _constant(params: CardParams, f: Fighter) -> tuple[int, int]:
    if params.name in BONUSES:
        applies, attack, health = BONUSES[params.name]
        return (attack, health) if applies(f) else (0, 0)
    found = aura(params.text)
    return (found.attack, found.health) if found and found.helps(f) else (0, 0)


def doubled(f: Fighter, attack: int, health: int) -> tuple[int, int]:
    """What a character makes of a bonus."""
    if f.name in ("Dubly", "Triply"):
        return attack * (1 + f.copies), health * (1 + f.copies)
    if f.name == "Burn Beard":
        return attack, health + attack * f.copies
    return attack, health


def shielded(f: Fighter, attacker: Fighter | None) -> bool:
    """Soltak Ancient protects those behind it, unless they attack."""
    if _front(f) or f is attacker:
        return False
    guards = [s for s, behind in SUPPORTS.items() if f.slot in behind]
    return any(g.name == "Soltak Ancient" for g in f.side.alive(guards))


# The start of a fight


def goes_first(side: Side) -> bool:
    names = {p.name for p in side.treasures + side.spells}
    return bool(
        names & {"Hermes' Sandals", "Hermes' Magic Beans"}
    ) or side.is_hero("Sad Dracula")


def start(fight: Fight, sides: tuple[Side, Side]) -> None:
    """Characters and treasures, then spells, then those who attack at once.

    The order among characters and treasures depends on something we do not see,
    perhaps on when they were bought, so chance decides.
    """
    for side in sides:
        waiting = [f for f in side.alive() if f.name in START]
        waiting += [p for p in side.treasures if p.name in START_TREASURES]
        while waiting:
            source = fight.pick("order", side, waiting)
            waiting.remove(source)
            if isinstance(source, CardParams):
                for _ in range(side.times(source)):
                    START_TREASURES[source.name](fight, side)
                    fight.settle()
            elif not source.dead:
                START[source.name](fight, source)
    for side in sides:
        for params in side.spells:
            if params.name in START_SPELLS:
                for _ in range(1 + _echoes(side, params)):
                    START_SPELLS[params.name](fight, side)
                    fight.settle()
    for side in sides:
        for f in side.alive():
            if f.name == "Lightning Dragon" and not f.dead:
                fight.attack(f)


def _echoes(side: Side, spell: CardParams) -> int:
    """How many more times a spell is cast."""
    rods = side.count("Forking Rod") if spell.cost <= 2 else 0
    return side.count("Wand of Weirding") + rods


def _hit_all(fight: Fight, targets: list[Fighter], amount: int) -> None:
    hurt = [f for f in targets if fight.damage(f, amount)]
    for f in hurt:
        if f.health > 0 and f.name != "Trojan Donkey":
            survived(fight, f)
    fight.settle()
    for f in hurt:  # these find the places of the dead free
        if f.name == "Trojan Donkey" and not f.dead:
            survived(fight, f)


def _meteors(fight: Fight, side: Side) -> None:
    _hit_all(fight, [f for s in fight.sides for f in s.alive()], 1)


def _gosling(fight: Fight, side: Side) -> None:
    if board := side.alive():
        lowest = min(f.attack for f in board)
        options = [f for f in board if f.attack == lowest]
        fight.give(fight.pick("give", "Ugly Gosling Helm", options), 10, 10)


def _owl(fight: Fight, side: Side) -> None:
    for f in side.alive():
        fight.give(f, 2, 2, lasting=True)


def _round_table(fight: Fight, side: Side) -> None:
    # All bonuses are set before the first is given, as Echowood grows with each.
    most = [(f, max(f.attack, f.health)) for f in side.alive()]
    lacking = [(f, top - f.attack, top - f.health) for f, top in most]
    for f, attack, health in lacking:
        fight.give(f, attack, health)


def _beans(fight: Fight, side: Side) -> None:
    if board := side.alive():
        fight.give(fight.pick("give", "Jack's Jumping Beans", board), 4, 4)


START_TREASURES = {
    "Ring of Meteors": _meteors,
    "Ugly Gosling Helm": _gosling,
    "Ivory Owl": _owl,
    "The Round Table": _round_table,
    "Jack's Jumping Beans": _beans,
}


def _earthquake(fight: Fight, side: Side) -> None:
    _hit_all(fight, fight.other(side).alive(range(FRONT_ROW)), 2)


def _bolt(slots: range, amount: int):
    def cast(fight: Fight, side: Side) -> None:
        if options := fight.other(side).alive(slots):
            _hit_all(fight, [fight.pick("damage", None, options)], amount)

    return cast


def _fireball(fight: Fight, side: Side) -> None:
    enemies = fight.other(side)
    if options := enemies.alive(range(FRONT_ROW)):
        target = fight.pick("damage", None, options)
        _hit_all(fight, [target, *enemies.alive(SUPPORTS[target.slot])], 3)


def _shrivel(fight: Fight, side: Side) -> None:
    if options := fight.other(side).alive():
        target = fight.pick("give", "Shrivel", options)
        target.attack = max(target.attack - 12, 0)
        target.health -= 12
        target.full -= 12


def _poison(fight: Fight, side: Side) -> None:
    if options := fight.other(side).alive():
        target = fight.pick("give", "Poison Apple", options)
        target.health = target.full = 1


def _fog(fight: Fight, side: Side) -> None:
    options = [f for f in fight.other(side).alive() if f.has("Ranged")]
    if options:
        fight.pick("give", "Fog", options).attack = 1


def _toil(fight: Fight, side: Side) -> None:
    options = side.alive()
    for _ in range(min(2, len(options))):
        target = fight.pick("give", "Toil and Trouble", options)
        options.remove(target)
        fight.give(target, 2, 2, lasting=True)


def _pigomorph(fight: Fight, side: Side) -> None:
    if options := fight.other(side).alive():
        fight.transform(fight.pick("transform", None, options), named(fight, PIG))


START_SPELLS = {
    "Falling Stars": _meteors,
    "Earthquake": _earthquake,
    "Lightning Bolt": _bolt(range(FRONT_ROW, 7), 10),
    "Smite": _bolt(range(7), 30),
    "Fireball": _fireball,
    "Shrivel": _shrivel,
    "Poison Apple": _poison,
    "Fog": _fog,
    "Pigomorph": _pigomorph,
    "Toil and Trouble": _toil,
}


def _arthur(fight: Fight, f: Fighter) -> None:
    for other in f.side.alive():
        if other.golden and other.is_a("Royal"):
            fight.give(other, 2 * f.copies, 2 * f.copies, lasting=True)


def _heartwood(fight: Fight, f: Fighter) -> None:
    amount = 2 * f.copies * (1 + f.side.count("Evil Eye"))
    for other in _supported(f):
        if other.is_a("Treant"):
            fight.give(other, amount, amount, lasting=True)


def _robin(fight: Fight, f: Fighter) -> None:
    if enemies := fight.other(f.side).alive():
        most = max(e.attack for e in enemies)
        options = [e for e in enemies if e.attack == most]
        strongest = fight.pick("give", f, options)
        strongest.attack = max(strongest.attack - 7 * f.copies, 0)
    least = min(a.attack for a in f.side.alive())
    options = [a for a in f.side.alive() if a.attack == least]
    fight.give(fight.pick("give", f, options), 7 * f.copies, 0)


def _ashwood(fight: Fight, f: Fighter) -> None:
    amount = f.health * f.copies
    for other in f.side.alive():
        if other.is_a("Treant"):
            fight.give(other, amount, 0)


def _lordy(fight: Fight, f: Fighter) -> None:
    dwarves = [other for other in f.side.alive() if other.is_a("Dwarf")]
    amount = 2 * f.copies * len(dwarves)
    for other in dwarves:
        fight.give(other, amount, amount)


START = {
    "King Arthur": _arthur,
    "Heartwood Guardian": _heartwood,
    "Robin Wood": _robin,
    "Ashwood Elm": _ashwood,
    "Lordy": _lordy,
}


# Attacking


def _supported(f: Fighter) -> list[Fighter]:
    """Those in front of a character in the back row."""
    if _front(f):
        return []
    slots = range(FRONT_ROW)
    if not f.side.count("Horn of Olympus"):
        slots = [slot for slot, behind in SUPPORTS.items() if f.slot in behind]
    return f.side.alive(slots)


def _behind(f: Fighter) -> list[Fighter]:
    return f.side.alive(SUPPORTS.get(f.slot, ()))


def _helpers(f: Fighter, name: str) -> list[Fighter]:
    """Characters by this name whose Support reaches this one."""
    slots = SUPPORTS.get(f.slot, ())  # the one in front may have just died
    if slots and f.side.count("Horn of Olympus"):
        slots = (4, 5, 6)
    return [o for o in f.side.alive(slots) if o.name == name]


def _slays(f: Fighter) -> bool:
    """Whether a character has a Slay ability, its own or one it was given."""
    return bool(
        (f.has("Slay") and f.name != "Brave Princess")  # hers is a quest
        or _helpers(f, "Riverwish Mermaid")
        or (f.slot < 7 and f.is_a("Royal") and f.side.count("Cursed Throne"))
        or (_leader(f) and f.side.is_hero("Sad Dracula"))
    )


def before_attack(fight: Fight, f: Fighter, target: Fighter) -> Fighter:
    """What happens between choosing a target and hitting it. Returns the target."""
    if f.name == "The White Stag":
        for other in _behind(f):
            fight.give(other, 3 * f.copies, 3 * f.copies)
    if f.is_a("Monster"):
        for other in f.side.alive():
            if other.name == "Oni Tyrant":
                fight.give(f, 13 * other.copies, 13 * other.copies)
    if spears := f.side.count("Spear of Achilles"):
        fight.give(f, 7 * spears, 7 * spears)
    if f.name == "Medusa" and target.name != STATUE:
        statue = named(fight, STATUE, health=3 if f.golden else 6)
        target = fight.transform(target, statue)
    if target.name == "Rotten Appletree":
        f.health = f.full = 1
    return target


def after_attack(fight: Fight, f: Fighter) -> None:
    if f.name == "Copycat":
        for other in _behind(f):
            for _ in range(f.copies):
                _last_breath(fight, other)
        fight.settle()


def slew(fight: Fight, f: Fighter, victim: Fighter) -> None:
    """The attacker killed its target."""
    effects = []
    if f.name == "Brave Princess":
        progress(f)
    if f.has("Slay"):
        effects.append(SLAY.get(f.name, lambda *_: None))
    for other in _helpers(f, "Riverwish Mermaid"):
        effects.append(_grow(other.copies, other.copies))
    if thrones := f.side.count("Cursed Throne") * f.is_a("Royal"):
        effects.append(_grow(thrones, thrones))
    if f.side.is_hero("Sad Dracula") and _leader(f):
        effects.append(_grow(2, 0))
    if f.side.is_hero("Trophy Hunter") and f.name in LAST_BREATH:
        effects.append(lambda fight, f, victim: _last_breath(fight, f))
    eye = 1 + f.side.count("Evil Eye")
    repeats = 1 + eye * sum(baba.copies for baba in _helpers(f, "Baba Yaga"))
    for effect in effects:
        for _ in range(repeats):
            effect(fight, f, victim)
            _slay_triggered(fight, f)
    fight.settle()


def _slay_triggered(fight: Fight, f: Fighter) -> None:
    for other in f.side.alive():
        if other.name == "Shadow Assassin":
            fight.give(other, other.copies, 0, lasting=True)
        if other.name == "Jormungand" and other is not f:
            fight.give(other, 20 * other.copies, 20 * other.copies)
    f.side.spoils.gold += f.side.count("Bounty Board")
    if moons := f.side.count("Bad Moon"):
        fight.give(f, moons, 2 * moons, lasting=True)


def _grow(attack: int, health: int):
    return lambda fight, f, victim: fight.give(f, attack, health, lasting=True)


def _grow_by(attack: int, health: int):
    return lambda fight, f, victim: fight.give(
        f, attack * f.copies, health * f.copies, lasting=True
    )


def _jormungand(fight: Fight, f: Fighter, victim: Fighter) -> None:
    fight.give(f, 20 * f.copies, 20 * f.copies)


def _chupacabra(fight: Fight, f: Fighter, victim: Fighter) -> None:
    f.side.spoils.monsters += f.copies
    for other in _everywhere(f.side, f):
        if other.is_a("Monster"):
            fight.give(other, f.copies, 0, lasting=True)


def _everywhere(side: Side, *more: Fighter) -> list[Fighter]:
    """Also the dead that we started with, who will be back."""
    return list(dict.fromkeys([*side.alive(), *more, *side.fighters]))


def _spoil(name: str):
    def effect(fight: Fight, f: Fighter, victim: Fighter) -> None:
        spoils = f.side.spoils
        setattr(spoils, name, getattr(spoils, name) + f.copies)

    return effect


def _ogre(fight: Fight, f: Fighter, victim: Fighter) -> None:
    f.side.spoils.recruits.append(f.golden)


# Quests, and what else only shows after the fight


def progress(f: Fighter, amount: int = 1) -> None:
    if f.quest:
        f.quest = max(0, f.quest - amount)


def dealt(f: Fighter, amount: int) -> None:
    if f.name == "Hercules":
        progress(f, amount)


def grown(f: Fighter) -> None:
    if f.name == "Lancelot" and max(f.attack, f.health) >= 25:
        progress(f)


def echo(f: Fighter, attack: int, health: int) -> None:
    """Echowood gains what another one of its side does, but not what it loses. What it
    gains this way does not count for a second Echowood."""
    attack, health = max(attack, 0), max(health, 0)
    if not (attack or health):
        return
    for other in f.side.alive():
        if other.name == "Echowood" and other is not f:
            other.attack += attack * other.copies
            other.health += health * other.copies
            other.full += health * other.copies


def _first_dead(fight: Fight, f: Fighter) -> None:
    side = f.side
    if side.spoils.first_dead is None:
        side.spoils.first_dead = f.root  # not the Statue it may be by now
        coins, charon = 4 * side.count("Coin of Charon"), side.is_hero("Charon")
        fight.give(f, coins + 2 * charon, coins + charon, lasting=True)
    if f.is_a("Monster") and (manuals := side.count("Monster Manual")):
        fight.give(f, 2 * manuals, 0, lasting=True)
    if f.name == "Humpty Dumpty":
        f.root.broken = True


def _polywoggle(fight: Fight, f: Fighter, victim: Fighter) -> None:
    level = min(f.side.level + 1, 6)
    options = pool(fight, f.golden, lambda p: p.level == level)
    if f.dead:
        f.root.reborn = True
    elif options:
        # What it had gained stays.
        new = fight.pick("transform", f, options)
        stats = (
            new.attack + f.attack - f.params.attack,
            new.health + f.full - f.params.health,
        )
        fight.transform(f, new, stats, f.bonus)
        f.root.became = new


def _siren(fight: Fight, f: Fighter, victim: Fighter) -> None:
    for _ in range(f.copies):
        fight.summon(f.side, victim.params, f.slot, victim.remains)


SLAY = {
    "Vain-Pire": _grow_by(1, 1),
    "Lancelot": _grow_by(2, 2),
    "Jormungand": _jormungand,
    "The Chupacabra": _chupacabra,
    "Polywoggle": _polywoggle,
    "Southern Siren": _siren,
    "Ogre Princess": _ogre,
    "Kitty Cutpurse": _spoil("gold"),
    "Feasting Dragon": _spoil("offers"),
    "Aon": _spoil("discount"),
}


# Damage and death


def survived(fight: Fight, f: Fighter) -> None:
    for other in f.side.alive():
        if other.name == "Darkwood Creeper":
            fight.give(f, other.copies, 0, lasting=True)
    if f.name == "Greedy":
        f.side.spoils.gold += f.copies
    if f.name == "The Nutcracker":
        progress(f)
    if f.name == "Angry":
        for other in f.side.alive():
            if other.is_a("Dwarf"):
                fight.give(other, 2 * f.copies, 2 * f.copies)
    if f.name == "Trojan Donkey":
        level = f.side.level
        options = pool(
            fight, False, lambda p: p.level == level if f.golden else p.level <= level
        )
        if options and len(f.side.board) < 7:
            fight.summon(f.side, fight.pick("summon", f, options), f.slot)


def died(fight: Fight, f: Fighter) -> None:
    side = f.side
    _first_dead(fight, f)
    _last_breath(fight, f)
    for other in side.alive():
        if other.name == "Water Wraith" and _adjacent(other, f):
            fight.give(other, other.copies, other.copies, lasting=True)
        if other.name == "Bearded Vulture" and f.is_a("Animal"):
            fight.give(other, 3 * other.copies, 3 * other.copies)
        if other.name == "Queen of Hearts" and f.is_a("Evil"):
            fight.give(other, 2 * other.copies, 2 * other.copies)
    if _front(f) and (rings := side.count("Ring of Thunder")):
        for other in _behind(f):
            fight.give(other, rings, rings)
    if sabers := fight.other(side).count("Dracula's Saber"):
        for other in fight.other(side).alive():
            fight.give(other, sabers, sabers)
    if f.is_a("Evil"):
        for _ in range(side.count("Ancient Sarcophagus")):
            if options := [e for e in fight.other(side).alive() if e.health > 0]:
                target = fight.pick("damage", None, options)
                if fight.damage(target, 3) and target.health > 0:
                    survived(fight, target)
    if side.is_hero("Mordred") and side.hand and "Mordred" not in side.used:
        side.used.add("Mordred")
        first = side.hand[0]  # which stays in the hand too
        fight.summon(side, first.params, f.slot, (first.attack, first.health))
    flying = next((card for card in side.hand if card.name == "Time Flies"), None)
    if flying and len(side.board) < 7:
        side.hand.remove(flying)
        stats = flying.attack, flying.health
        fight.summon(side, flying.params, f.slot, stats)
    if side.count("Phoenix Feather") and "Phoenix Feather" not in side.used:
        if f.attack >= max((other.attack for other in side.alive()), default=0):
            side.used.add("Phoenix Feather")
            fight.summon(side, f.params, f.slot, f.remains)
    if f.starter and _front(f) and side.count("Mirror Mirror"):
        fight.summon(side, plain(fight, f.params), f.slot, (1, 1))


def avenge(fight: Fight, f: Fighter) -> None:
    """One of ours was attacked and killed."""
    if f.is_a("Royal"):
        for other in f.side.alive():
            if other.name == "Court Wizard" and not other.dead:
                fight.attack(other)


def _adjacent(a: Fighter, b: Fighter) -> bool:
    return abs(a.slot - b.slot) == 1 and _front(a) == _front(b)


def summoned(fight: Fight, f: Fighter) -> None:
    side = f.side
    if side.is_hero("Geppetto"):
        fight.give(f, side.level, side.level)
    if portals := side.count("Summoning Portal"):
        fight.give(f, 2 * portals * side.summoned, 2 * portals * side.summoned)
    for other in side.alive():
        if other.name == "Hungry Hungry Hippocampus" and f.is_a("Animal"):
            fight.give(other, 0, 2 * other.copies, lasting=True)
    if copies := side.count("Reduplicator"):
        if "Reduplicator" not in side.used:
            side.used.add("Reduplicator")
            for _ in range(copies):
                attack, health = f.bonus
                stats = f.attack - attack, f.health - health
                fight.summon(side, f.params, f.slot, stats)


def _last_breath(fight: Fight, f: Fighter) -> None:
    if f.name not in LAST_BREATH:
        return
    LAST_BREATH[f.name](fight, f)
    if f.side.is_hero("Muerte") and "Muerte" not in f.side.used:
        f.side.used.add("Muerte")
        LAST_BREATH[f.name](fight, f)


def _summon(name: str, count: int = 1):
    """Some of a kind, golden if the one who died was."""

    def breath(fight: Fight, f: Fighter) -> None:
        for _ in range(count):
            stats = SUMMONED[name]
            params = named(fight, name, attack=stats * f.copies)
            fight.summon(f.side, params, f.slot)

    return breath


SUMMONED = {CAT: 1, SHEEP: 1, BIG_PIG: 3, "Papa Bear": 4, "Mama Bear": 6}


def _mama(fight: Fight, f: Fighter) -> None:
    params = named(fight, "Mama Bear", attack=6 * f.params.attack // 4)
    fight.summon(f.side, params, f.slot)


def _romeo(fight: Fight, f: Fighter) -> None:
    juliet = next((d for d in f.side.dead if d.name == "Juliet"), None)
    if juliet:
        more, stats = 7 * f.copies, (juliet.attack, juliet.full)
        if new := fight.summon(f.side, juliet.params, f.slot, stats):
            f.side.dead.remove(juliet)
            fight.give(new, more, more, lasting=True)


def _spirit(fight: Fight, f: Fighter) -> None:
    if options := f.side.alive():
        target = fight.pick("give", f, options)
        fight.give(target, f.attack * f.copies, f.full * f.copies)


def _good_boy(fight: Fight, f: Fighter) -> None:
    for other in f.side.alive():
        if other.is_a("Good") and other is not f:
            fight.give(other, f.attack * f.copies, f.full * f.copies)


def _pea(fight: Fight, f: Fighter) -> None:
    for slot in SUPPORTS.get(f.slot, ()):
        for other in f.side.alive([slot]):
            if other.has("Support"):
                fight.give(other, f.attack * f.copies, f.full * f.copies)


def _mummy(fight: Fight, f: Fighter) -> None:
    if options := [e for e in fight.other(f.side).alive() if e.health > 0]:
        target = fight.pick("damage", f, options)
        if fight.damage(target, f.attack * f.copies) and target.health > 0:
            survived(fight, target)


def _prize(fight: Fight, f: Fighter) -> None:
    fight.other(f.side).spoils.gold += f.copies


def _lucky(fight: Fight, f: Fighter) -> None:
    f.side.spoils.lucky += f.copies


def _puff(fight: Fight, f: Fighter) -> None:
    f.side.spoils.puffs += f.copies
    for other in _everywhere(f.side):
        if other.name.endswith("Puff Puff"):
            fight.give(other, f.copies, f.copies, lasting=True)


def _pumpkin(fight: Fight, f: Fighter) -> None:
    for dead in [d for d in f.side.dead if d.is_a("Evil")]:
        options = pool(
            fight,
            f.golden,
            lambda p: "Evil" in p.subtypes and p.level < dead.params.level,
        )
        if options and len(f.side.board) < 7:
            fight.summon(f.side, fight.pick("summon", f, options), f.slot)


def _wombats(fight: Fight, f: Fighter) -> None:
    options = pool(fight, f.golden, lambda p: p.level <= f.side.level)
    if options and len(f.side.board) < 7:
        new = fight.pick("summon", f, options)
        stats = new.attack + f.attack * f.copies, new.health + f.full * f.copies
        fight.summon(f.side, new, f.slot, stats)


def _tweedle(fight: Fight, f: Fighter) -> None:
    params = named(fight, "Tweedle Dum")
    stats = f.full * f.copies, f.attack * f.copies
    fight.summon(f.side, params, f.slot, stats)


LAST_BREATH = {
    "Black Cat": _summon(CAT),
    "Princess Peep": _summon(SHEEP, 3),
    "Three Big Pigs": _summon(BIG_PIG, 3),
    "Baby Bear": _summon("Papa Bear"),
    "Papa Bear": _mama,
    "Romeo": _romeo,
    "Friendly Spirit": _spirit,
    "Good Boy": _good_boy,
    "Empress Pea": _pea,
    "Wretched Mummy": _mummy,
    "Puff Puff": _puff,
    "Baby Puff Puff": _puff,
    "The Great Pumpkin": _pumpkin,
    "Wombats in Disguise": _wombats,
    "Tweedle Dee": _tweedle,
    "Prized Pig": _prize,
    "Lucky": _lucky,
}


# Looking cards up


def named(fight: Fight, name: str, **stats: int) -> CardParams:
    """A plain card by name; some summoned ones exist in several sizes."""
    known = fight.cards.plain[name]
    return next(p for p in known if all(getattr(p, k) == v for k, v in stats.items()))


def plain(fight: Fight, params: CardParams) -> CardParams:
    known = fight.cards.plain.get(params.name)  # Triply is always golden
    return named(fight, params.name) if params.golden and known else params


def pool(
    fight: Fight, golden: bool, wanted: Callable[[CardParams], bool]
) -> list[CardParams]:
    """Characters that chance can bring, golden or not."""
    return [p for p in fight.cards.pool[golden] if wanted(p)]


HANDLED = (
    {"Beauty", "The World Tree", "Muerte", "Phoenix Feather", "Fallen Angel"}
    | {"Doombreath", "Wand of Weirding", "Lightning Dragon", "Time Flies"}
    | {"Rotten Appletree", "Medusa", "The White Stag", "Oni Tyrant"}
    | {"Copycat", "Soltak Ancient", "Dubly", "Triply", "Burn Beard", "Angry"}
    | {"Trojan Donkey", "Mordred", "Mihri, King Lion"}
    | {"Darkwood Creeper", "Water Wraith", "Bearded Vulture", "Queen of Hearts"}
    | {"Court Wizard", "Shadow Assassin", "Riverwish Mermaid", "Eye of Ares"}
    | {"Evil Eye", "Horn of Olympus", "Sword of Fire and Ice", "Ring of Thunder"}
    | {"Dracula's Saber", "Ancient Sarcophagus", "Mirror Mirror", "Bad Moon"}
    | {"Spear of Achilles", "Summoning Portal", "Reduplicator", "Cursed Throne"}
    | {"Geppetto", "Pup the Magic Dragon", "Sad Dracula", "Echowood", "Cupid"}
    | {*BONUSES, *START, *START_SPELLS, *START_TREASURES, *SLAY, *LAST_BREATH}
)


def covered(params: CardParams) -> bool:
    """Whether the engine plays out all that a card does in a fight."""
    if params.name in NOT_IN_FIGHTS or params.name in HANDLED or not params.text:
        return True
    return bool(aura(params.text) or support(params.text))
