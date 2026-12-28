"""The shop, played out in memory: no server and no waiting.

    stock = Stock(catalog)        # once, for any number of games
    shop = Shop(stock, hero, random.Random(1))
    shop.next_round()
    while not shop.done:
        move = policy.choose(shop.state, legal_moves(shop.state, catalog))
        shop.apply(move)
    fight = Fight(cards, shop.side(), other.side(), rng)

`shop.state` is the same GameState that the server's messages build up, so whatever
plays on the server can play here. The rules were worked out from recorded games: see
docs/shop-engine.md. What single cards do is in shop_cards.py. `Shop.unknown` names
the cards we hold that the engine ignores although they matter in the shop.
"""

import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from . import shop_cards
from .abilities import doubled
from .catalog import SUBTYPES, CardParams
from .fight import Fighter, Side
from .moves import BOARD_SLOTS, HAND_SLOTS, ROLL_COST, Move, moves_in
from .protocol import Card, Player, Zone
from .state import Choice, GameState, Phase

MAX_LEVEL, XP_PER_LEVEL, START_LEVEL = 6, 3, 2
MAX_GOLD = 12
START_HEALTH = 40
TREASURE_SLOTS = range(3)
MAX_TREASURE_LEVEL = 7
SKIP_GOLD = 2  # for not taking a treasure
TREASURE_CHOICES = 3
TOP_LEVEL_WEIGHT = 0.7  # characters of level 6 turn up less often than the others
TREASURE_TEXT, HERO_TEXT = "Choose a Treasure", "Pick a new hero"
HERO_CHOICES = 4
OURS = (Zone.CHARACTER, Zone.HAND)
_SUBTYPE_IDS = {name: number for number, name in SUBTYPES.items()}


class Stock:
    """The catalog, sorted for looking up what a shop can bring in."""

    def __init__(self, catalog: dict[int, CardParams]):
        self.catalog = catalog
        self.by_id = {p.id: p for p in catalog.values()}
        self.pool: dict[str, list[CardParams]] = defaultdict(list)
        self.goldens: dict[str, CardParams] = {}
        self.plain: dict[str, CardParams] = {}
        for params in catalog.values():
            if params.type == "Character":
                kind = self.goldens if params.golden else self.plain
                kind.setdefault(params.name, params)
            if params.in_pool and not params.golden:
                self.pool[params.type].append(params)

    def up_to(self, kind: str, level: int) -> list[CardParams]:
        return [p for p in self.pool[kind] if p.level <= level]

    def of_level(self, kind: str, level: int) -> list[CardParams]:
        return [p for p in self.pool[kind] if p.level == level]

    def golden(self, params: CardParams) -> CardParams | None:
        """What a character upgrades to."""
        if params.golden:
            return None
        name = shop_cards.UPGRADES_TO.get(params.name, params.name)
        return self.goldens.get(name)

    def bare(self, name: str) -> CardParams:
        """Any card by its name, not upgraded."""
        return next(p for p in self.catalog.values() if p.name == name and not p.golden)

    def family(self, params: CardParams) -> str:
        """Characters that merge with each other share this."""
        return params.goldens_with or params.id


@dataclass(eq=False)
class Item:
    """A card on the table, with only what belongs to the card itself."""

    id: str
    params: CardParams
    zone: Zone
    slot: int
    attack: int = 0  # what lasts, without what others on the table give it
    health: int = 0
    brawl: tuple[int, int] = (0, 0)  # until the end of the next fight
    if_won: tuple[int, int] = (0, 0)  # what of that stays after a win
    price: int | None = None  # if it is not the usual one
    counter: int = 0
    tribes: frozenset[str] | None = None  # if they changed
    new: bool = False  # got this round
    before: CardParams | None = None  # what it is again after the next fight

    @property
    def name(self) -> str:
        return self.params.name

    @property
    def spot(self) -> tuple[Zone, int]:
        return self.zone, self.slot

    @property
    def is_character(self) -> bool:
        return self.params.type == "Character"

    @property
    def copies(self) -> int:
        """How many times an ability counts."""
        return 2 if self.params.golden else 1

    @property
    def gained(self) -> tuple[int, int]:
        return self.attack - self.params.attack, self.health - self.params.health

    @property
    def golden(self) -> bool:
        return self.params.golden

    def is_a(self, tribe: str | None) -> bool:
        known = self.params.subtypes if self.tribes is None else self.tribes
        return tribe is None or tribe in known

    def give(self, attack: int, health: int, lasting: bool = True) -> None:
        attack, health = doubled(self, attack, health)
        if lasting:
            self.attack, self.health = self.attack + attack, self.health + health
        else:
            self.brawl = self.brawl[0] + attack, self.brawl[1] + health


@dataclass
class Pick:
    """A choice that waits for an answer."""

    text: str
    options: list[Item]
    skip_gold: int = SKIP_GOLD


@dataclass
class Run:
    """What is remembered from round to round, besides the cards."""

    next_gold: int = 0  # extra gold for the next round
    next_xp: int = 0
    gifts: list = field(default_factory=list)  # cards that come with the next round
    cheaper: int = 0  # how often a character in the next shop costs 2 less
    kills: int = 0  # Zippee the Zombee
    consoled: int = 0  # treasures Morgan le Fay found for losing health
    offer_bonus: tuple[int, int] = (0, 0)  # what new characters in the shop have
    monster_attack: int = 0  # The Chupacabra: for Monsters everywhere, new ones too
    puffs: tuple[int, int] = (0, 0)  # the same for Puff Puffs
    spells_cast: int = 0
    spell_discount: int = 0  # Aon: this round only
    free_spells: set[str] = field(default_factory=set)  # The Sphinx
    royals_upgraded: int = 0
    one_level: bool = False  # Goldilocks: the next shop has only our level
    finished_quests: set[str] = field(default_factory=set)  # never offered again


class Shop:
    def __init__(
        self,
        stock: Stock,
        hero: CardParams | None = None,
        rng: random.Random | None = None,
        name: str = "me",
        health: int = START_HEALTH,
    ):
        self.stock, self.rng, self.hero = stock, rng or random.Random(), hero
        self.items: dict[str, Item] = {}
        self.picks: list[Pick] = []
        self.run = Run()
        self.round, self.gold, self.locked, self.done = 0, 0, False, False
        self.level, self.xp, self.health = START_LEVEL, 0, health
        self.income = 0
        self.spell_used = False  # no more spells this round
        self.spells: list[CardParams] = []  # cast this round, for the fight
        self.bought = 0  # characters, this round
        self.moves_left = moves_in(1)  # Game ends the turn when there are none
        self.crowded = False  # the card just bought shares its slot
        self._ids = 0
        self.state = GameState()
        self.state.me = name
        shop_cards.begin(self)

    # Chance: the replay of recorded turns overrides these

    def pick(self, why: str, options: Sequence):
        """One of the options, by chance."""
        return self.rng.choice(options)

    def offer(self, kind: str, slot: int) -> CardParams | None:
        """What turns up in a slot of the shop."""
        options = [p for p in self.offered(kind) if shop_cards.fits(self, p, slot)]
        if not options:
            return None
        if kind == "Character":
            weights = [TOP_LEVEL_WEIGHT if p.level == 6 else 1 for p in options]
            return self.rng.choices(options, weights)[0]
        return self.rng.choice(options)

    def treasures_offered(self, level: int) -> list[CardParams]:
        held = {item.name for item in self.zone(Zone.TREASURE).values()}
        options = self.stock.of_level("Treasure", level)
        options = [p for p in options if p.name not in held]
        return self.rng.sample(options, min(TREASURE_CHOICES, len(options)))

    def new_id(self) -> str:
        self._ids += 1
        return f"{self._ids:032x}"

    # Looking around

    def zone(self, *zones: Zone) -> dict[int, Item] | dict[tuple[Zone, int], Item]:
        """The cards in a zone by slot, or in several zones by zone and slot."""
        found = sorted(
            (item for item in self.items.values() if item.zone in zones),
            key=lambda item: item.spot,
        )
        if len(zones) == 1:
            return {item.slot: item for item in found}
        return {item.spot: item for item in found}

    def ours(self) -> list[Item]:
        """Characters on the board, then those in the hand."""
        found = [i for i in self.items.values() if i.is_character and i.zone in OURS]
        return sorted(found, key=lambda item: item.spot)

    @property
    def everyone(self) -> set[str]:
        """Tribes that all our characters belong to."""
        return self._bare_side().everyone

    def is_a(self, item: Item, tribe: str | None) -> bool:
        return item.is_a(tribe) or tribe in self.everyone

    def is_hero(self, name: str) -> bool:
        return self.hero is not None and self.hero.name == name

    def times(self, treasure: str) -> int:
        """How often a treasure works: twice with Mimic, for example."""
        return self._bare_side().count(treasure)

    @property
    def unknown(self) -> set[str]:
        held = [item.params for item in self.items.values() if item.zone != Zone.SHOP]
        if self.hero:
            held.append(self.hero)
        return {p.name for p in held if p.name in shop_cards.NOT_HANDLED}

    def offered(self, kind: str) -> list[CardParams]:
        """What can turn up in the shop now, before chance."""
        options = self.stock.up_to(kind, self.level)
        if kind == "Spell":
            if self.level == MAX_LEVEL:  # experience is worth nothing by then
                options = [p for p in options if p.name not in shop_cards.GIVES_XP]
            return options
        lowest = self.level if self.run.one_level else shop_cards.lowest_level(self)
        out = self.run.finished_quests | {
            item.name for item in self.ours() if "Quest" in item.params.keywords
        }
        return [p for p in options if p.level >= lowest and p.name not in out]

    # The round

    def next_round(self) -> None:
        """What happens from the end of one fight to the player's first move."""
        self.round += 1
        for item in self.items.values():
            item.brawl, item.if_won, item.new = (0, 0), (0, 0), False
            if item.before:
                shop_cards.transform(self, item, item.before)
                item.before, item.new = None, False
        self.done, self.spell_used, self.spells, self.bought = False, False, [], 0
        self.moves_left = moves_in(self.round)
        self.income = min(self.round + 1, MAX_GOLD)
        self.gold = self.income + self.run.next_gold + shop_cards.extra_income(self)
        if self.round > 1:
            self.gain_xp(1 + self.run.next_xp)
        self.run.next_gold = self.run.next_xp = 0
        kept = self.locked
        self.locked = False
        self.stock_shop(kept, starts=True)
        shop_cards.round_started(self)
        self.merge()
        self.show()

    def fought(self, side: Side, foe: Side, won: bool | None, damage: int = 0) -> None:
        """Take over what a fight changed. `side` is the one we gave for it, `won` is
        None after a draw and `damage` is what the loser takes."""
        if won is False:
            self.health -= damage
        shop_cards.fought(self, side, foe, won)

    def gain_xp(self, amount: int) -> None:
        for _ in range(amount):
            if self.level == MAX_LEVEL:
                self.xp = 0
                return
            self.xp += 1
            if self.xp == XP_PER_LEVEL:
                self.xp = 0
                shop_cards.level_up(self)

    def stock_shop(self, keep: bool = False, starts: bool = False) -> None:
        """Fill the shop. A locked one keeps its cards and fills the gaps. As a round
        starts, the last of its new characters can be one that was destined to come."""
        if not keep:
            for item in self.zone(Zone.SHOP).values():
                del self.items[item.id]
        taken = set(self.zone(Zone.SHOP))
        empty = [(slot, kind) for slot, kind in shop_cards.slots(self) if slot not in taken]
        last = max((slot for slot, kind in empty if kind == "Character"), default=None)
        fate = shop_cards.destined(self) if starts else None
        for slot, kind in empty:
            params = fate if fate and slot == last else self.offer(kind, slot)
            if params:
                item = self.add(params, Zone.SHOP, slot)
                item.give(*shop_cards.fresh(self, params, slot))
        self.run.one_level = False

    # Moves

    def apply(self, move: Move) -> None:
        """Do one of the moves that legal_moves gives for the state."""
        item = self.items.get(move.card.id) if move.card else None
        target = self.items.get(move.target.id) if move.target else None
        match move.kind:
            case "buy":
                self.buy(item, move.zone, move.slot)
            case "sell":
                self.sell(item)
            case "play" | "reposition":
                self.move(item, move.zone, move.slot)
            case "roll":
                self.gold -= ROLL_COST
                self.roll()
            case "lock":
                self.locked = not self.locked
            case "cast":
                self.cast(item, target)
            case "pick":
                self.answer(move.card.id, target)
            case "skip":
                self.answer(None)
            case "end turn":
                self.done = True
            case _:
                raise ValueError(f"unknown move: {move.kind}")
        self.moves_left = max(self.moves_left - 1, 0)
        shop_cards.hurt(self)
        self.merge()
        self.show()

    def roll(self) -> None:
        self.locked = False
        self.stock_shop()
        shop_cards.rolled(self)

    def buy(self, item: Item, zone: Zone, slot: int) -> None:
        self.gold -= self.cost(item)
        self.place(item, zone, slot)
        item.price, item.new = None, True
        self.bought += 1
        shop_cards.bought(self, item)
        self.merge(item)
        self.crowded = False

    def place(self, item: Item, zone: Zone, slot: int) -> None:
        """Put a card in from outside; whatever is there goes to a free slot. A spell
        cannot go to the board, so then the new card does."""
        there = self.zone(zone).get(slot)
        item.zone, item.slot = zone, slot
        if there and there is not item:
            free = self.free_spot()
            if free and free[0] == Zone.CHARACTER and not there.is_character:
                item.zone, item.slot = free
            elif free and (free[0] == Zone.HAND or not self._mergeable(item)):
                there.zone, there.slot = free
            else:  # both share the slot, until a triple makes room
                self.crowded = True

    def free_spot(self) -> tuple[Zone, int] | None:
        """The hand comes first."""
        taken = self.zone(*OURS)
        spots = [(Zone.HAND, s) for s in HAND_SLOTS]
        spots += [(Zone.CHARACTER, s) for s in BOARD_SLOTS]
        return next((spot for spot in spots if spot not in taken), None)

    def move(self, item: Item, zone: Zone, slot: int) -> None:
        there = self.zone(zone).get(slot)
        if there:
            there.zone, there.slot = item.spot
        item.zone, item.slot = zone, slot

    def sell(self, item: Item) -> None:
        self.gold += shop_cards.SALE_GOLD.get(item.name, 1) * (
            item.copies if item.name in shop_cards.SALE_GOLD else 1
        )
        del self.items[item.id]

    def cast(self, item: Item, target: Item | None = None) -> None:
        price = self.cost(item)
        self.gold -= price
        del self.items[item.id]
        self.spell_used = not shop_cards.casts_again(item.params)
        if self.is_hero("The Sphinx") or self.is_hero("Mask"):  # who can become it
            self.run.free_spells.add(item.name)
        self.spells.append(item.params)
        shop_cards.cast(self, item, target, price)

    # Upgrades and treasures

    def merge(self, last: Item | None = None) -> None:
        """Upgrade characters that are there often enough.

        The upgraded one has the gains of all of them. It stands where the last one was
        put. If there was no room for that one, it stands where one of the others was.
        """
        while found := self._mergeable(last):
            copies, place = found
            # A Lonely Prince and a Frog Prince make an upgraded Frog Prince.
            kinds = [c.params for c in copies if c.params.id != c.params.goldens_with]
            golden = self.stock.golden((kinds or [place.params])[0])
            gained = [sum(c.gained[i] for c in copies) for i in (0, 1)]
            if golden.name == "Triply":  # what counted twice now counts three times
                gained = [amount * 3 // 2 for amount in gained]
            attack, health = golden.attack + gained[0], golden.health + gained[1]
            brawl = tuple(sum(c.brawl[i] for c in copies) for i in (0, 1))
            if_won = tuple(sum(c.if_won[i] for c in copies) for i in (0, 1))
            for copy in copies:
                del self.items[copy.id]
            new = self.add(golden, place.zone, place.slot)
            new.attack, new.health = attack, health
            new.brawl, new.if_won = brawl, if_won
            new.new, new.tribes = True, place.tribes
            level = shop_cards.triple_reward(self, new)
            if level:
                self.find_treasure(level)
            shop_cards.upgraded(self, new)

    def _mergeable(self, last: Item | None) -> tuple[list[Item], Item] | None:
        families: dict[str, list[Item]] = defaultdict(list)
        for item in self.ours():
            if not item.params.golden:
                families[self.stock.family(item.params)].append(item)
        for copies in families.values():
            needed = shop_cards.copies_needed(self, copies[0].params)
            if needed and len(copies) >= needed and self.stock.golden(copies[0].params):
                place = last if last in copies else copies[0]
                if self.crowded:
                    place = self.pick("place", [c for c in copies if c is not last])
                rest = [c for c in copies if c is not place][: needed - 1]
                return [place, *rest], place
        return None

    def upgrade(self, item: Item) -> None:
        """Upgrade a character without needing copies."""
        golden = self.stock.golden(item.params)
        gained = item.gained
        item.params, item.before = golden, None
        item.attack, item.health = golden.attack + gained[0], golden.health + gained[1]
        shop_cards.fulfilled(self, golden)

    def find_treasure(self, level: int) -> None:
        level = shop_cards.treasure_level(self, level)
        for item in list(self.zone(Zone.TREASURE).values()):
            if item.name in shop_cards.BETTER_TREASURES:
                del self.items[item.id]
        self.choose_treasure(self.treasures_offered(min(level, MAX_TREASURE_LEVEL)))

    def choose_treasure(self, options: Sequence[CardParams]) -> None:
        items = [Item(self.new_id(), p, Zone.TREASURE, 0) for p in options]
        if items:
            self.picks.append(Pick(TREASURE_TEXT, items))

    def find_hero(self) -> None:
        others = [p for p in self.stock.pool["Hero"] if p is not self.hero]
        found = self.heroes_offered(others)
        items = [Item(self.new_id(), p, Zone.HERO, 0) for p in found]
        self.picks.append(Pick(HERO_TEXT, items, 0))

    def heroes_offered(self, options: list[CardParams]) -> list[CardParams]:
        return self.rng.sample(options, min(HERO_CHOICES, len(options)))

    def answer(self, chosen: str | None, replaced: Item | None = None) -> None:
        pick = self.picks.pop(0)
        if chosen is None:
            self.gold += pick.skip_gold
            return
        item = next(i for i in pick.options if i.id == chosen)
        if item.params.type == "Hero":
            self.hero = item.params
            if not self.is_hero("The Sphinx"):
                self.run.free_spells = set()
            shop_cards.became(self)
            return
        if replaced:
            del self.items[replaced.id]
            shop_cards.lost_treasure(self, replaced)
        taken = self.zone(Zone.TREASURE)
        item.slot = next(s for s in TREASURE_SLOTS if s not in taken)
        self.items[item.id] = item
        shop_cards.got_treasure(self, item)

    def add(
        self,
        params: CardParams,
        zone: Zone,
        slot: int,
        gains: tuple[int, int] = (0, 0),
    ) -> Item:
        attack, health = params.attack + gains[0], params.health + gains[1]
        item = Item(self.new_id(), params, zone, slot, attack, health)
        item.counter = shop_cards.QUESTS.get(params.name, 0)
        self.items[item.id] = item
        return item

    def receive(self, params: CardParams) -> Item | None:
        """Get a card in the first free slot, if there is one. Spells only go to the
        hand: in the recordings none is ever on the board."""
        spot, spell = self.free_spot(), params.type == "Spell"
        if spot is None or spell and spot[0] != Zone.HAND:
            return None
        item = self.add(params, *spot)
        item.new = True
        item.price = 0 if spell else None
        return item

    # What the player and the fight see

    def cost(self, item: Item) -> int:
        cost = item.params.cost if item.price is None else item.price
        return max(0, cost - shop_cards.discount(self, item))

    def _bare_side(self) -> Side:
        treasures = [i.params for i in self.zone(Zone.TREASURE).values()]
        royals = self.run.royals_upgraded
        return Side([], self.level, treasures, hero=self.hero, royals=royals)

    def side(self) -> Side:
        """Our side for a fight, with the bonuses the characters have now."""
        side = self._bare_side()
        fighters = [self._fighter(item) for item in self.zone(Zone.CHARACTER).values()]
        hand = [self._fighter(i) for i in self.ours() if i.zone == Zone.HAND]
        side = Side(
            fighters, self.level, side.treasures, list(self.spells), self.hero, hand,
            self.run.monster_attack, self.run.royals_upgraded,
        )  # fmt: skip
        for fighter in fighters:
            extra = shop_cards.bonus(self, side, fighter)
            fighter.attack += extra[0]
            fighter.health += extra[1]
            fighter.full = fighter.health
        if any(fighter.name == "Shoulder Faeries" for fighter in fighters):
            shown = self.stats()  # what they copy counts for the whole fight
            for item, f in zip(self.zone(Zone.CHARACTER).values(), fighters, strict=True):
                if f.name == "Shoulder Faeries":
                    f.attack, f.health = shown[item.id]
                    f.full = f.health
        return side

    def _fighter(self, item: Item) -> Fighter:
        tribes = item.params.subtypes if item.tribes is None else item.tribes
        attack, health = item.attack + item.brawl[0], item.health + item.brawl[1]
        tribes, quest = frozenset(tribes), item.counter
        return Fighter(item.params, attack, health, item.slot, tribes, quest=quest)

    def stats(self) -> dict[str, tuple[int, int]]:
        """Attack and health of every character as shown, bonuses included."""
        side = self._bare_side()
        board = {i.id: self._fighter(i) for i in self.zone(Zone.CHARACTER).values()}
        side = Side(
            list(board.values()), self.level, side.treasures, hero=self.hero,
            royals=side.royals,
        )  # fmt: skip
        shown = {}
        for item in self.items.values():
            if not item.is_character:
                continue
            fighter = board.get(item.id)
            if fighter is None:
                fighter = self._fighter(item)
                fighter.slot, fighter.side = shop_cards.NOWHERE, side
                fighter.tribes |= side.everyone
            extra = shop_cards.bonus(self, side, fighter)
            shown[item.id] = fighter.attack + extra[0], fighter.health + extra[1]
        shop_cards.copy_best(self, shown)
        return shown

    def show(self) -> None:
        """Bring the state up to date with the table."""
        state, me = self.state, self.state.me
        state.phase = Phase.BRAWL if self.done else Phase.SHOP
        state.round, state.gold_per_turn = self.round, self.income
        state.shop_locked, state.moves_left = self.locked, self.moves_left
        hero = self.hero
        if hero and (me not in state.heroes or state.heroes[me].template != hero.uuid):
            item = Item(self.new_id(), hero, Zone.HERO, 0)
            state.heroes[me] = self._card(item, (0, self.health))
        state.players[me] = Player(
            self.health, self.gold, self.xp, XP_PER_LEVEL, self.level, 1, 0,
            len(self.zone(Zone.TREASURE)), 32767, me, me,
            state.heroes[me].id if hero else None, hero.uuid if hero else None,
        )  # fmt: skip
        stats, counts = self.stats(), self._counts()
        state.cards = {
            item.id: self._card(item, stats.get(item.id, (0, 0)), counts)
            for item in self.items.values()
        }
        state.choice = self._choice()

    def _choice(self) -> Choice | None:
        if not self.picks:
            return None
        pick = self.picks[0]
        held = self.zone(Zone.TREASURE)
        treasure = pick.options[0].params.type == "Treasure"
        full = treasure and len(held) == len(TREASURE_SLOTS)
        old = [self.state.cards[i.id] for i in held.values()] if full else []
        cards = tuple(self._card(i, (0, 0)) for i in pick.options)
        return Choice(pick.text, True, pick.skip_gold, cards, tuple(old))

    def _counts(self) -> dict:
        """How many of each family we have, and how many the shop has."""
        counts: dict = defaultdict(int)
        for item in self.items.values():
            if item.is_character and not item.golden:
                family = self.stock.family(item.params)
                counts[("shop", family) if item.zone == Zone.SHOP else family] += 1
        return counts

    def _card(self, item: Item, stats: tuple[int, int], counts=None) -> Card:
        params, cost = item.params, self.cost(item)
        targets = pair = triple = None
        movable = item.zone != Zone.SHOP or cost <= self.gold
        if params.type == "Spell":
            wanted = shop_cards.targets(self, params)
            targets = None if wanted is None else [t.id for t in wanted]
            movable = movable and not self.spell_used
        elif item.zone == Zone.SHOP and counts is not None and not params.golden:
            needed = shop_cards.copies_needed(self, params)
            if needed and self.stock.golden(params):
                have = counts[self.stock.family(params)]
                triple = have >= needed - 1
                offers = counts["shop", self.stock.family(params)]
                pair = not triple and (have > 0 or offers >= needed)
        if item.zone == Zone.SHOP and item.is_character:
            movable = movable and (triple or self.free_spot() is not None)
        tribes = item.tribes
        return Card(
            item.id, params.uuid, item.zone == Zone.SHOP and self.locked,
            targets is not None, params.golden, movable, bool(pair), bool(triple),
            item.zone, item.slot, cost, *stats, item.counter, 0,
            None if tribes is None else sorted(_SUBTYPE_IDS[t] for t in tribes),
            None, targets, self.state.me, "", "", "",
        )  # fmt: skip


def shop_from(
    state: GameState,
    stock: Stock,
    kind: type[Shop] = Shop,
    spell_used: bool = False,
    run: Run | None = None,
) -> Shop:
    """A shop that goes on from a state, for example one the server sent.

    What the server does not show is guessed: characters get all of the stats that no
    one on the table explains as their own, for good.
    """
    template = state.player.hero_template if state.player else None
    hero = stock.catalog.get(template)
    shop = kind(stock, None)
    shop.items, shop.picks, shop.hero = {}, [], hero
    shop.state.me = state.me
    shop.round, shop.gold, shop.level = state.round, state.gold, state.level
    shop.health, shop.locked = state.health, state.shop_locked
    left = state.moves_left
    shop.moves_left = moves_in(state.round) if left is None else left
    shop.xp = state.player.experience
    shop.income, shop.spell_used = state.gold_per_turn, spell_used
    for card in state.cards.values():
        params = stock.catalog.get(card.template)
        if params is None:
            continue
        tribes = card.subtypes
        shop.items[card.id] = Item(
            card.id, params, card.zone, card.slot, card.attack, card.health,
            counter=card.counter,
            tribes=None if tribes is None else frozenset(SUBTYPES[t] for t in tribes),
        )  # fmt: skip
    if run is not None:
        shop.run = run
    # Shoulder Faeries copy the others, so they can only be right in the end.
    for _ in range(2):
        stats = shop.stats()
        for item in shop.items.values():
            if item.is_character:
                shown = state.cards[item.id]
                item.attack -= stats[item.id][0] - shown.attack
                item.health -= stats[item.id][1] - shown.health
    for item in shop.items.values():
        cost = state.cards[item.id].cost
        if cost != shop.cost(item):
            item.price = cost + shop_cards.discount(shop, item)
    if state.choice:
        options = [
            Item(c.id, stock.catalog[c.template], c.zone, 0) for c in state.choice.cards
        ]
        shop.picks = [Pick(state.choice.text, options, state.choice.skip_value)]
    shop.show()
    return shop
