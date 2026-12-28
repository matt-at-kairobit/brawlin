"""What cards do in the shop. The rules around them are in shop.py."""

from dataclasses import dataclass
from types import SimpleNamespace

from . import abilities
from .catalog import CardParams
from .evaluate import plain_text
from .fight import Fighter, Side
from .moves import BOARD_SLOTS
from .protocol import Zone

SHOP_SLOTS = 7
GIFT_SLOT = 6
CHARACTERS = ((7, 5), (3, 4), (1, 3))  # from this round on, so many in the shop
NOWHERE = 99  # the slot of a character that is not on the board
UPGRADES_TO = {"Dubly": "Triply"}
PUFFS = {"Baby Puff Puff", "Puff Puff"}
NEVER_UPGRADE = PUFFS | {"Test Dummy"}
SALE_GOLD = {"Golden Chicken": 2}  # twice that if upgraded
GIVES_XP = {"Turkish Delight", "Wish Upon a Star", "The End"}
GENIE = "Genie's Wish"
AGAIN = "You can cast another spell this round"
QUESTS = {  # how much is left to do
    "Cinder-Ella": 4, "Brave Princess": 3, "The Nutcracker": 4, "Princess Wight": 7,
    "Lancelot": 1, "Hercules": 100,
}  # fmt: skip
BETTER_TREASURES = {"Magic Runes": 1, "Treasure Map": 2}  # gone once used
GOLD_EACH_ROUND = {"Spinning Wheel": 1, "Fool's Gold": 4}

# Cards that matter in the shop but do nothing here yet.
NOT_HANDLED = {"Black Prism", "Snow Angel", "Croc Bait"}


# Bonuses that others on the table give


def bonus(shop, side: Side, fighter: Fighter) -> tuple[int, int]:
    attack, health = abilities.bonus(SimpleNamespace(sides=(side,)), fighter)
    more = 0
    if fighter.name == "Gingerbread Knight" and shop.health <= 20:
        more = 7 * fighter.copies
    elif fighter.name == "Scion of the Storm":
        more = 2 * fighter.copies * shop.run.spells_cast
    return attack + more, health + more


def copy_best(shop, shown: dict[str, tuple[int, int]]) -> None:
    """Shoulder Faeries have the attack of the strongest Evil character on the board
    and the health of the healthiest Good one."""
    board = shop.zone(Zone.CHARACTER).values()
    others = [i for i in board if i.is_character and i.name != "Shoulder Faeries"]
    attacks = [shown[i.id][0] for i in others if shop.is_a(i, "Evil")]
    healths = [shown[i.id][1] for i in others if shop.is_a(i, "Good")]
    for item in shop.items.values():
        if item.name == "Shoulder Faeries":
            attack, health = shown[item.id]
            if attacks:
                attack += max(attacks) * item.copies - item.params.attack
            if healths:
                health += max(healths) * item.copies - item.params.health
            shown[item.id] = attack, health


# The shop itself


def slots(shop) -> list[tuple[int, str]]:
    """Which slots the shop fills, and with what."""
    count = next(n for start, n in CHARACTERS if shop.round >= start)
    end = 5
    if shop.is_hero("Pied Piper"):
        count, end = count + 1, 5 if shop.round < 3 else 6
    found = [(slot, "Character") for slot in range(end - count, end)]
    if shop.times("Fool's Gold") or shop.is_hero("Loki"):
        return found
    spells = 1 + shop.times("Big Book of Spells") + shop.is_hero("Potion Master")
    spells += shop.is_hero("The Sphinx") and shop.health <= 20
    return found + [(s, "Spell") for s in range(end, min(end + spells, SHOP_SLOTS))]


def fits(shop, params: CardParams, slot: int) -> bool:
    """Whether a card can turn up in a slot."""
    if shop.is_hero("Pied Piper") and params.type == "Character":
        first = min(slot for slot, _ in slots(shop))
        return slot != first or "Animal" in params.subtypes
    return True


def level_up(shop) -> None:
    if shop.is_hero("Peter Pants"):
        attack, health = shop.run.offer_bonus
        shop.run.offer_bonus = attack + 1, health + 1
        return
    shop.level += 1
    if shop.is_hero("Goldilocks"):
        shop.gold += 2
        shop.run.one_level = True
    elif shop.is_hero("Phoenix Angel"):
        _good_gift(shop)
    elif shop.is_hero("Mask") and shop.level == 3:
        for _ in range(2):
            shop.receive(shop.stock.bare("It Was All a Dream"))
    elif shop.is_hero("Grandmother") and shop.level == 6:
        shop.hero = shop.stock.bare("Big Bad Wolf")
    elif shop.is_hero("Apocalypse") and shop.level == 6:
        _apocalypse(shop)


def _apocalypse(shop) -> None:
    """The board and the hand are gone, and strangers take the board, all different."""
    for item in list(shop.zone(Zone.CHARACTER, Zone.HAND).values()):
        del shop.items[item.id]
    options = shop.stock.of_level("Character", shop.level)
    for slot in BOARD_SLOTS:
        params = shop.pick("gain", options)
        shop.add(params, Zone.CHARACTER, slot).new = True
        options.remove(params)


def _good_gift(shop) -> None:
    options = shop.stock.of_level("Character", shop.level)
    options = [p for p in options if "Good" in p.subtypes]
    shop.receive(shop.pick("gain", options))


def lowest_level(shop) -> int:
    shadow = shop.is_hero("Pan's Shadow") and shop.level >= 4
    return 4 if shadow or shop.times("Staff of the Old Toad") else 2


def fresh(shop, params: CardParams, slot: int | None = None) -> tuple[int, int]:
    """What a character has gained when it turns up in the shop."""
    if params.type != "Character":
        return 0, 0
    attack, health = shop.run.offer_bonus
    extra = shop.times("Fairy Tail") + 10 * shop.times("Embiggening Stone")
    tribes = {*params.subtypes, *shop.everyone}
    if "Monster" in tribes:
        attack += shop.run.monster_attack
    if params.name in PUFFS:
        attack, health = attack + shop.run.puffs[0], health + shop.run.puffs[1]
    if shop.is_hero("Pied Piper") and slot == min(s for s, _ in slots(shop)):
        extra += 1
    if "Dwarf" in tribes:
        extra += sum(i.copies for i in shop.ours() if i.name == "Princess Wight")
    return attack + extra, health + extra


def discount(shop, item) -> int:
    if item.params.type == "Spell" and item.zone == Zone.SHOP:
        if item.name in shop.run.free_spells and shop.is_hero("The Sphinx"):
            return item.params.cost
        fixed = 2 * shop.times("Merlin's Hat") + shop.times("Moonsong Horn")
        return fixed + shop.run.spell_discount
    if item.is_character and shop.is_hero("Xelhua") and item.zone == Zone.SHOP:
        return max(0, item.params.cost - 3)
    return 0


def rolled(shop) -> None:
    """The player rolled, or Free Roll did."""
    offers = [i for i in shop.zone(Zone.SHOP).values() if i.is_character]
    if shop.is_hero("Mad Catter") and offers:
        shop.pick("give", offers).give(shop.level, shop.level)


# The round


def begin(shop) -> None:
    if shop.is_hero("Skip, the Time Skipper"):
        shop.round = 1
        shop.gain_xp(2)
    elif shop.is_hero("Peter Pants"):
        shop.level = 3
    became(shop)


STARTS_WITH = {  # heroes and the cards they bring, also when picked later
    "Gwen": ("Knighthood",), "Rumplestiltskin": ("Spinning Gold",),
    "The Headless Horseman": ("Kidnap",) * 3, "Puffy": ("Baby Puff Puff",),
}  # fmt: skip


def became(shop) -> None:
    """A hero was picked."""
    for name in STARTS_WITH.get(shop.hero.name, ()) if shop.hero else ():
        shop.receive(shop.stock.bare(name))
    if shop.is_hero("Phoenix Angel") and shop.round:
        _good_gift(shop)
    if shop.is_hero("Goldilocks") and shop.round:
        shop.gold += 2
        shop.run.one_level = True


def extra_income(shop) -> int:
    extra = sum(gold * shop.times(name) for name, gold in GOLD_EACH_ROUND.items())
    return extra + shop.is_hero("The Cursed King") + shop.is_hero("Sharebear")


def fought(shop, side: Side, foe: Side, won: bool | None) -> None:
    """What the last fight changes, for our cards and for the next round."""
    run, spoils = shop.run, side.spoils
    spells = [spell.name for spell in side.spells]
    board = shop.zone(Zone.CHARACTER)
    quests = []
    for f in side.fighters:
        item = board[f.slot]
        if f.broken:
            del shop.items[item.id]
            continue
        if f.became:
            transform(shop, item, f.became)
        elif f.reborn:
            level = min(shop.level + 1, 6)
            into = shop.pick("reborn", shop.stock.of_level("Character", level))
            if item.golden:
                into = shop.stock.golden(into) or into
            transform(shop, item, into)
        item.attack, item.health = item.attack + f.gained[0], item.health + f.gained[1]
        if won:
            item.attack += item.if_won[0]
            item.health += item.if_won[1]
            if not f.dead and (eggs := shop.times("Easter Egg")):
                item.give(eggs, eggs)
        if f.quest < item.counter:
            quests.append((item, item.counter - f.quest))
    for item in shop.items.values():
        if not item.is_character or item.zone == Zone.CHARACTER:
            continue
        if shop.is_a(item, "Monster"):
            item.give(spoils.monsters, 0)
        if item.name in PUFFS:
            item.give(spoils.puffs, spoils.puffs)
        if item.zone == Zone.SHOP:
            item.give(spoils.offers, spoils.offers)
    run.monster_attack += spoils.monsters
    run.puffs = run.puffs[0] + spoils.puffs, run.puffs[1] + spoils.puffs
    run.offer_bonus = tuple(bonus + spoils.offers for bonus in run.offer_bonus)
    run.spell_discount, run.cheaper = spoils.discount, spoils.lucky

    run.next_gold += spoils.gold + foe.is_hero("Sharebear")
    run.next_gold += sum(2 * f.copies for f in side.alive() if f.name == "Prized Pig")
    if saves := shop.times("Piggie Bank"):
        run.next_gold += shop.gold + saves * (shop.gold // 5)
    if won:
        run.next_gold += 3 * spells.count("Reckless Wager")
        run.next_xp += spells.count("Wish Upon a Star")
        run.gifts += [Gift(level=shop.level)] * spells.count("For Glory!")
    shop.health += shop.times("Ring of Regeneration") + shop.is_hero("Iggy")
    if shop.is_hero("The Cursed King") and not shop.spells:
        shop.health -= 3
    run.gifts += [Gift(level=shop.level * same) for same in spoils.recruits]
    if victim := foe.spoils.first_dead:
        copies = spells.count("Kidnap") + shop.times("Gloves of Thieving")
        run.gifts += [Gift(victim.params, stats=victim.remains)] * copies
    if shop.is_hero("Zippee the Zombee"):
        run.kills += foe.fallen
        while run.kills >= 15:
            run.kills -= 15
            run.gifts.append(Gift(shop.stock.bare("Evil Twin")))
    for item, amount in quests:
        quest(shop, item, amount)
    _treasures_after(shop, foe, won)
    hurt(shop)


def hurt(shop) -> None:
    """Morgan le Fay finds a treasure at 20 health and another at 5."""
    if shop.is_hero("Morgan le Fay"):
        while shop.run.consoled < 2 and shop.health <= (20, 5)[shop.run.consoled]:
            shop.run.consoled += 1
            shop.find_treasure(shop.level)


def _treasures_after(shop, foe: Side, won: bool | None) -> None:
    for item in list(shop.zone(Zone.TREASURE).values()):
        times = shop.times(item.name)
        if item.name == "The Holy Grail":
            shop.run.next_gold += 1000 * times
        elif item.name == "Secret Stash" and won is False:
            shop.run.next_gold += 3 * times
            shop.health += 3 * times
        elif item.name == "Krampus' Sleigh" and won:
            shop.run.next_gold += 5 * times
            shop.choose_treasure(foe.treasures)
        elif item.name == "Locked Chest":
            item.counter -= 1
            if item.counter > 0:
                continue
            shop.find_treasure(3)
        elif item.name == "Pandora's Box":
            options = shop.stock.of_level("Treasure", 7)
            shop.add(shop.pick("gain", options), Zone.TREASURE, item.slot)
        elif item.name != "Needle Nose Daggers" or won is not False:
            continue
        shop.items.pop(item.id, None)


@dataclass
class Gift:
    """A card that comes with the next round; a random character if none is given."""

    params: CardParams | None = None
    level: int = 0  # 0 for any up to ours
    stats: tuple[int, int] | None = None


def _give(shop, gift: Gift) -> None:
    params = gift.params
    if params is None:
        level = gift.level
        options = (
            shop.stock.of_level("Character", level)
            if level
            else shop.stock.up_to("Character", shop.level)
        )
        params = shop.pick("gain", options)
    item = shop.receive(params)
    if item is None:  # no room, so it waits in the shop for free
        if GIFT_SLOT in shop.zone(Zone.SHOP):
            return
        item = shop.add(params, Zone.SHOP, GIFT_SLOT)
        item.price = 0
    if gift.stats:
        item.attack, item.health = gift.stats


# The Fates: a copy of the first character we buy comes with every round, until we have
# the upgraded one. It is kept among the gifts, with this level, and stays there without
# a card once that is done.
DESTINED = -1


def destined(shop) -> CardParams | None:
    """Who has to be in the shop as a round starts."""
    if not shop.is_hero("The Fates"):
        return None
    return next((g.params for g in shop.run.gifts if g.level == DESTINED), None)


def destine(shop, params: CardParams | None, instead_of: str | None = None) -> None:
    """Choose who is destined, if nobody was, or somebody else instead of this one."""
    gifts = shop.run.gifts
    if instead_of is None:
        if all(gift.level != DESTINED for gift in gifts):
            shop.run.gifts = [*gifts, Gift(params, DESTINED)]
        return
    shop.run.gifts = [
        Gift(params, DESTINED)
        if gift.level == DESTINED and gift.params and gift.params.name == instead_of
        else gift
        for gift in gifts
    ]


def fulfilled(shop, golden: CardParams) -> None:
    """Somebody was upgraded."""
    fate = next((g.params for g in shop.run.gifts if g.level == DESTINED), None)
    if fate and shop.stock.golden(fate) == golden:
        destine(shop, None, instead_of=fate.name)


def round_started(shop) -> None:
    gifts = shop.run.gifts
    shop.run.gifts = [gift for gift in gifts if gift.level == DESTINED]
    for gift in gifts:
        if gift.level != DESTINED:
            _give(shop, gift)
    for _ in range(shop.run.cheaper):
        offers = [i for i in shop.zone(Zone.SHOP).values() if i.is_character]
        if offers:
            item = shop.pick("cheaper", offers)
            item.price = max(0, shop.cost(item) - 2) + discount(shop, item)
    shop.run.cheaper = 0
    if shop.is_hero("Loki"):
        _by_chance(shop, shop.stock.up_to("Spell", shop.level))
    for item in shop.ours():
        if item.name == "Happy Little Tree" and shop.round > 1:
            item.give(0, 2 * item.copies)


# Upgrades and treasures


def copies_needed(shop, params: CardParams) -> int:
    """How many make an upgraded one; 0 if it has none."""
    if params.name in NEVER_UPGRADE:
        return 0
    if params.name == "Nian, Sea Terror" or shop.is_hero("King Midas"):
        return 2
    if shop.times("Sky Castle") and "Royal" in {*params.subtypes, *shop.everyone}:
        return 2
    if shop.is_hero("Wonder Waddle") and params.level == 2:
        return 2 if "Animal" in params.subtypes else 3
    return 3


def triple_reward(shop, new) -> int:
    """The level of the treasure an upgrade gives, or 0."""
    if shop.is_hero("King Midas"):
        return 0
    return 4 if new.name == "Blind Mouse" else new.params.level


def treasure_level(shop, level: int) -> int:
    level += shop.is_hero("Hoard Dragon")
    for item in shop.zone(Zone.TREASURE).values():
        level += BETTER_TREASURES.get(item.name, 0)
    return level


def quest(shop, item, amount: int = 1) -> None:
    """Get on with a quest. The reward is a treasure and an upgrade."""
    if item.counter <= 0:
        return
    item.counter = max(0, item.counter - amount)
    if item.counter == 0:
        level = item.params.level + shop.times("Noble Steed")
        if shop.stock.golden(item.params):
            shop.upgrade(item)
        shop.run.finished_quests.add(item.name)
        shop.find_treasure(level)


def upgraded(shop, new) -> None:
    fulfilled(shop, new.params)
    if shop.is_a(new, "Royal"):
        shop.run.royals_upgraded += 1


def got_treasure(shop, item) -> None:
    if item.name == "Fancy Pants":
        shop.bought = 0  # so the next character still counts as the first
    if item.name == "Locked Chest":
        item.counter = 3
    if shop.is_hero("Sir Galahad"):
        for each in shop.ours():
            each.give(1, 1)


def lost_treasure(shop, item) -> None:
    if item.name == "Skip's Skipping Stone":
        shop.gain_xp(2)
        shop.health += 2


# Buying


def bought(shop, new) -> None:
    if shop.is_hero("The Fates"):
        destine(shop, new.params)
    for item in shop.ours():
        if item is not new and item.name == "Hungry Hungry Hippocampus":
            if shop.is_a(new, "Animal"):
                item.give(0, 2 * item.copies)
        elif item.name == "Princess Wight" and shop.is_a(new, "Dwarf"):
            quest(shop, item)
    if shop.is_a(new, "Royal") and new.name != "Lonely Prince":
        for item in list(shop.items.values()):
            if item.name == "Lonely Prince":  # those in the shop too
                transform(shop, item, "Frog Prince")
        destine(shop, shop.stock.plain["Frog Prince"], instead_of="Lonely Prince")
    midas = [i for i in shop.zone(Zone.TREASURE).values() if i.name == "Hand of Midas"]
    if midas and shop.stock.golden(new.params):
        shop.upgrade(new)
        del shop.items[midas[0].id]
    if shop.bought == 1:
        times = shop.times("Fancy Pants")
        new.give(3 * times, 3 * times)
    if shop.is_a(new, "Evil"):
        times = shop.times("Dark Contract")
        new.give(5 * times, 5 * times, lasting=False)


def transform(shop, item, into: str | CardParams) -> None:
    """The new character keeps what the old one had gained."""
    if isinstance(into, str):
        kind = shop.stock.goldens if item.params.golden else shop.stock.plain
        into = kind[into]
    gained = item.gained
    item.params, item.tribes, item.counter, item.new = into, None, 0, True
    item.attack, item.health = into.attack + gained[0], into.health + gained[1]


# Spells

LASTING = {  # attack and health for the target
    "Sugar and Spice": (1, 1), "Witch's Brew": (1, 1), "Beauty's Influence": (0, 4),
    "Expo-Natural Growth": (0, 7), "Jekyll's Concoction": (3, 3),
    "Burning Palm": (4, 0), "Stoneskin": (0, 4), "Fierceify": (10, 0),
    "Gigantify": (0, 10),
}  # fmt: skip
THIS_BRAWL = {
    "Magic Research": (1, 1), "Luna's Grace": (3, 3), "Potion of Heroism": (2, 0),
    "Blaze of Glory": (10, 0), "Queen's Grace": (7, 7), "Wizard's Test": (4, 4),
}  # fmt: skip
LASTING_IF_WON = {"Magic Research", "Wizard's Test"}
AIMED = {  # at whom; None for any character
    "Sugar and Spice": "Good", "Witch's Brew": "Evil", "Beauty's Influence": "Evil",
    "Expo-Natural Growth": "Treant", "Jekyll's Concoction": "Monster",
    "Queen's Grace": "Royal", "Shard of the Ice Queen": "Good", "Evil Twin": "Good",
} | dict.fromkeys(
    ("Magic Research", "Luna's Grace", "Mixawizzle", "Potion of Heroism",
     "True Love's Kiss", "Blaze of Glory", "Burning Palm", "Feed the Kraken",
     "Stoneskin", "The End", "Wizard's Test", "Croc Bait", "Fierceify", "Gigantify",
     "Knighthood")
)  # fmt: skip


def casts_again(params: CardParams) -> bool:
    return AGAIN in plain_text(params.text)


def targets(shop, params: CardParams) -> list | None:
    """Whom a spell can be cast on, or None if it is not aimed."""
    if params.name not in AIMED:
        return None
    tribe = AIMED[params.name]
    found = [item for item in shop.ours() if shop.is_a(item, tribe)]
    if params.name == "Knighthood":
        found = [i for i in found if shop.stock.golden(i.params)]
    return found


def cast(shop, item, target, price: int) -> None:
    params, times = item.params, 1
    times += shop.times("Wand of Weirding")
    if params.cost <= 2:
        times += shop.times("Forking Rod")
    crystal = target is not None and shop.times("Crystal Ball")
    for _ in range(times):
        _spell_cast(shop)  # those who like spells come first
        if target is not None and target.id not in shop.items:
            continue  # the first one devoured it
        _effect(shop, params, target)
        if target is not None and target.id in shop.items:
            gain = 2 * shop.times("Boiling Beaker") + shop.is_hero("Potion Master")
            target.give(gain, gain)
            if target.name == "Sleeping Princess":
                transform(shop, target, "Awoken Princess")
    if crystal:
        shop.spell_used = False
    for _ in range(times if crystal else 0):
        taken = shop.zone(Zone.SHOP)
        free = [s for s in (5, 6, *range(5)) if s not in taken]
        if free and (new := shop.offer("Spell", free[0])):
            shop.add(new, Zone.SHOP, free[0])


def _spell_cast(shop) -> None:
    """What characters make of any spell."""
    shop.run.spells_cast += 1
    for item in shop.ours():
        if item.name == "Wizard's Familiar":
            item.give(item.copies, item.copies)
        elif item.name == "Spell Weaver":
            item.give(item.copies, 0)
        elif item.name == "Cinder-Ella":
            quest(shop, item)
        elif item.name == "Aon":
            for mage in shop.ours():
                if shop.is_a(mage, "Mage"):
                    mage.give(item.copies, 0)
    if shop.is_hero("Merlin") and (ours := shop.ours()):
        shop.pick("give", ours).give(1, 1)


def _effect(shop, params: CardParams, target) -> None:
    name = params.name
    if name in LASTING:
        target.give(*LASTING[name])
    elif name in THIS_BRAWL:
        before = target.brawl
        target.give(*THIS_BRAWL[name], lasting=False)
        if name in LASTING_IF_WON:
            given = [target.brawl[i] - before[i] for i in (0, 1)]
            target.if_won = target.if_won[0] + given[0], target.if_won[1] + given[1]
    if name in EFFECTS:
        EFFECTS[name](shop, target)


def _gold(amount: int):
    def effect(shop, target) -> None:
        shop.gold += amount

    return effect


def _fruit(shop, target) -> None:
    shop.gold += 1
    shop.health -= 2


def _kraken(shop, target) -> None:
    del shop.items[target.id]
    shop.gold += 2


def _the_end(shop, target) -> None:
    del shop.items[target.id]
    shop.health += target.params.level
    shop.gain_xp(1)


def _double(shop, target) -> None:
    shop.gold *= 2


def _heal(shop, target) -> None:
    shop.health += 1


def _xp(shop, target) -> None:
    shop.gain_xp(1)


def _roll(shop, target) -> None:
    shop.roll()


def _roll_the_dice(shop, target) -> None:
    offers = [i for i in shop.zone(Zone.SHOP).values() if i.is_character]
    spot = shop.free_spot()
    if offers and spot:
        item = shop.pick("take", offers)
        item.zone, item.slot = spot
        item.price, item.new = None, True
        item.give(1, 1)


def _shrink(shop, target) -> None:
    for item in shop.zone(Zone.SHOP).values():
        if item.is_character:
            item.price = max(0, (shop.cost(item)) - 1) + discount(shop, item)


def _candy(shop, target) -> None:
    for item in shop.ours():
        if item.new:
            item.give(1, 1)


def _athena(shop, target) -> None:
    for item in shop.ours():
        item.give(1, 1)


def _valkyries(shop, target) -> None:
    for item in shop.ours():
        item.give(4, 0, lasting=False)


def _party(shop, target) -> None:
    attack, health = shop.run.offer_bonus
    shop.run.offer_bonus = attack + 1, health + 1
    for item in shop.zone(Zone.SHOP).values():
        if item.is_character:
            item.give(1, 1)


def _beauty(shop, target) -> None:
    _become(target, "Good", "Evil")


def _become(target, new: str, old: str) -> None:
    tribes = target.params.subtypes if target.tribes is None else target.tribes
    target.tribes = frozenset(tribes) - {old} | {new}


def _mixawizzle(shop, target) -> None:
    before = target.before or target.params
    _change(1)(shop, target)
    if target.params is not before:
        target.before = before


def _change(level: int, tribe: str | None = None, extra: int = 0):
    """Transform into a random character of a level compared with the old one's."""

    def effect(shop, target) -> None:
        options = [
            p
            for p in shop.stock.of_level("Character", target.params.level + level)
            if tribe is None or tribe in p.subtypes
        ]
        if options:
            new = shop.pick("transform", options)
            if target.params.golden:
                new = shop.stock.golden(new) or new
            transform(shop, target, new)
        target.give(extra, extra)

    return effect


def _masquerade(shop, target) -> None:
    for item in shop.zone(Zone.SHOP).values():
        if item.is_character:
            _change(1)(shop, item)


def _twin(shop, target) -> None:
    new = shop.receive(target.params)
    if new:
        _become(new, "Evil", "Good")


def _knight(shop, target) -> None:
    if shop.stock.golden(target.params):  # not when a wand casts it a second time
        shop.upgrade(target)  # without a treasure


def _genie(shop, target) -> None:
    """Casts any other spell, at a random target. It counts as two spells."""
    options = shop.stock.up_to("Spell", shop.level)
    _by_chance(shop, [p for p in options if p.name != GENIE])


def _by_chance(shop, options: list[CardParams]) -> None:
    options = [p for p in options if targets(shop, p) != []]
    if options:
        params = shop.pick("spell", options)
        found = targets(shop, params)
        _spell_cast(shop)
        shop.spells.append(params)
        _effect(shop, params, shop.pick("target", found) if found else None)


def _hi_ho(shop, target) -> None:
    options = shop.stock.up_to("Character", shop.level)
    shop.receive(shop.pick("gain", [p for p in options if "Dwarf" in p.subtypes]))
    for item in shop.ours():
        if shop.is_a(item, "Dwarf"):
            item.give(1, 1)


def _dream(shop, target) -> None:
    shop.find_hero()


def _drink_me(shop, target) -> None:
    for item in shop.zone(Zone.SHOP).values():
        del shop.items[item.id]
    for slot in range(6):
        if params := shop.offer("Spell", slot):
            shop.add(params, Zone.SHOP, slot)


EFFECTS = {
    "Forbidden Fruit": _fruit, "Lucky Coin": _gold(1), "Feed the Kraken": _kraken,
    "The End": _the_end, "Spinning Gold": _double, "Healing Potion": _heal,
    "Turkish Delight": _xp, "Wish Upon a Star": _xp, "Free Roll": _roll,
    "Roll the Dice": _roll_the_dice, "Shrink Drink": _shrink, "Candy Cannon": _candy,
    "Blessing of Athena": _athena, "Ride of the Valkyries": _valkyries,
    "Gingerbread Party": _party, "Beauty's Influence": _beauty,
    "Shard of the Ice Queen": _change(0, "Evil", 1), "True Love's Kiss": _change(1),
    "Mixawizzle": _mixawizzle, "Masquerade Ball": _masquerade, "Evil Twin": _twin,
    "Knighthood": _knight, "Drink Me Potion": _drink_me, GENIE: _genie,
    "It Was All a Dream": _dream, "Hi Ho!": _hi_ho,
}  # fmt: skip
