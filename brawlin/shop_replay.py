"""Check the shop engine against recorded turns.

    for turn in turns(messages):
        for step in replay(turn, stock):
            print(step.kind, step.problems)

The recording says what the server did, so what the player asked for is worked out
from that. Each action is done in the engine too, with chance taken from the
recording, and then everything the server shows is compared. After a difference, the
engine goes on from what the server showed.
"""

from collections.abc import Generator, Iterable, Iterator
from dataclasses import dataclass, field

from . import shop_cards
from .fight import Cards
from .moves import Move
from .protocol import NO_GUID, Card, Message, Zone
from .replay import Recorded, play_again
from .shop import OURS, Run, Shop, Stock, shop_from
from .state import GameState

IGNORED = {"PlayFX", "PlayVO", "UpdateTurnTimer", "AddPlayer", "TransformCard"}


@dataclass
class Action:
    """One thing the player did, and all that came of it."""

    kind: str
    card: str | None = None
    zone: Zone | None = None
    slot: int | None = None
    target: str | None = None
    messages: list[Message] = field(default_factory=list)


@dataclass
class Step:
    kind: str
    card: str | None  # the name
    problems: list[str]


def turns(messages: Iterable[Message]) -> Iterator[list[Message]]:
    """The messages of each shop phase, from its start to the fight."""
    turn: list[Message] | None = None
    for message in messages:
        if message.name == "EnterShopPhase":
            turn = []
        if turn is not None:
            turn.append(message)
            if message.name == "EnterBrawlPhase":
                yield turn
                turn = None


def actions(turn: list[Message]) -> Iterator[tuple[GameState, Action]]:
    """What the player did, each with the state before it."""
    messages = [m for m in turn if m.name not in IGNORED]
    state = GameState()
    current = Action("start")
    before = state
    for i, message in enumerate(messages):
        found = _action(state, messages, i, current)
        if found:
            yield before, current
            before, current = _copy(state), found
        current.messages.append(message)
        state.apply(message)
    yield before, current


def _copy(state: GameState) -> GameState:
    new = GameState()
    new.__dict__.update(state.__dict__)
    for name in ("players", "heroes", "cards"):
        setattr(new, name, dict(getattr(state, name)))
    return new


def _action(
    state: GameState, messages: list[Message], i: int, current: Action
) -> Action | None:
    """The action that starts with a message, if one does."""
    message = messages[i]
    after = messages[i + 1] if i + 1 < len(messages) else None
    settled = any(m.name == "UpdateCard" for m in current.messages)
    if state.choice:
        ids = {c.id for c in state.choice.cards}
        if message.name == "CreateCard" and message["card"].zone == Zone.HERO:
            # A new hero gets a new id.
            for card in state.choice.cards:
                if card.template == message["card"].template:
                    return Action("pick", card.id)
        if message.name == "CreateCard" and message["card"].id in ids:
            if current.kind == "pick" and current.card is None:
                current.card = message["card"].id
                return None
            return Action("pick", message["card"].id)
        if message.name == "RemoveCard" and message["card"] in {
            c.id for c in state.choice.replaceable
        }:
            return Action("pick", target=message["card"])
        if message.name == "ModifyGold" and message["change"] == state.choice.skip_value:
            if current.kind != "pick":
                return Action("skip")
        return None
    match message.name:
        case "Roll":
            if current.kind == "roll" and len(current.messages) == 1:
                return None
            return None if current.kind == "cast" and not settled else Action("roll")
        case "ModifyGold" if after and message["change"] <= 0:
            card = state.cards.get(after["card"]) if "card" in after.fields else None
            if after.name == "Roll":
                return Action("roll")
            if after.name == "CastSpell":
                target = after["target"]
                return Action("cast", after["card"], target=target)
            if after.name == "MoveCard" and card and card.zone == Zone.SHOP:
                if after["zone"] in OURS:
                    return Action("buy", card.id, Zone(after["zone"]), after["slot"])
        case "MoveCard":
            card = state.cards.get(message["card"])
            if card is None or card.zone not in OURS or message["zone"] not in OURS:
                return None
            if current.kind in ("buy", "move") and len(current.messages) <= 2:
                last = current.messages[-1]
                if last.name == "MoveCard" and _makes_way(current, card, state):
                    return None
            if current.kind == "cast" and not settled:
                return None
            return Action("move", card.id, Zone(message["zone"]), message["slot"])
        case "RemoveCard":
            card = state.cards.get(message["card"])
            sold = after and after.name == "ModifyGold" and after["change"] > 0
            if card and card.zone in OURS and sold:
                if current.kind != "cast" or settled:
                    return Action("sell", card.id)
        case "UpdateLocked":
            return Action("lock")
        case "EnterBrawlPhase":
            return Action("end turn")
    return None


def _makes_way(current: Action, card, state: GameState) -> bool:
    """The card stood where the one just moved went."""
    moved = state.cards.get(current.card)
    return card.id != current.card and moved is not None and (
        (card.zone, card.slot) == (moved.zone, moved.slot)
    )  # fmt: skip


class ReplayShop(Shop):
    """A shop where chance is what it was in the recording."""

    stock: Stock

    def expect(self, messages: list[Message]) -> None:
        self.wrong: list[str] = []
        self.created = [m["card"] for m in messages if m.name == "CreateCard"]
        self.last = {}
        for m in messages:
            if m.name in ("CreateCard", "UpdateCard"):
                self.last[m["card"].id] = m["card"]
        self.offers = {c.slot: c for c in self.last.values() if c.zone == Zone.SHOP}
        self.discovers = [m for m in messages if m.name == "PresentDiscover"]

    def _take(self, test):
        """The next created card that fits."""
        for card in self.created:
            if card.template in self.stock.catalog and test(card):
                self.created.remove(card)
                return card
        return None

    def offer(self, kind, slot):
        def fits(card):
            same = (card.zone, card.slot) == (Zone.SHOP, slot)
            return same and self.stock.catalog[card.template].type == kind

        card = self._take(fits)
        if card is None:
            self.wrong.append(f"no {kind} came to slot {slot}")
            return None
        params = self.stock.catalog[card.template]
        if params not in self.offered(kind):
            self.wrong.append(f"{params.name} should not be offered")
        return params

    def treasures_offered(self, level):
        if not self.discovers and self.picks:
            return []  # only shown once the other choice is made
        if not self.discovers:
            self.wrong.append("no treasures were offered")
            return []
        cards = self.discovers.pop(0)["choices"]
        found = [self.stock.catalog[c.template] for c in cards]
        if any(p.level != level for p in found):
            self.wrong.append(f"treasures of level {found[0].level}, not {level}")
        return found

    def heroes_offered(self, options):
        cards = self.discovers.pop(0)["choices"]
        return [self.stock.catalog[c.template] for c in cards]

    def pick(self, why, options):
        choose = getattr(self, f"_pick_{why}", None)
        found = choose(options) if choose else None
        if found is None:
            self.wrong.append(f"cannot tell what chance did: {why}")
            return options[0]
        return found

    def _pick_transform(self, options):
        names = {p.name: p for p in options}
        card = self._take(lambda c: self.stock.catalog[c.template].name in names)
        return card and names[self.stock.catalog[card.template].name]

    _pick_reborn = _pick_spell = _pick_transform

    def _pick_gain(self, options):
        """Not what the shop offers, unless it is there for free."""
        names = {p.name: p for p in options}
        for wanted in (Zone.HAND, Zone.CHARACTER, Zone.TREASURE, Zone.SHOP):
            for card in self.created:
                params = self.stock.catalog.get(card.template)
                free = card.zone != Zone.SHOP or card.cost == 0
                if params and params.name in names and card.zone == wanted and free:
                    self.created.remove(card)
                    return names[params.name]
        return None

    def _pick_take(self, options):
        for item in options:
            if (card := self.last.get(item.id)) and card.zone in OURS:
                return item
        return None

    def _pick_place(self, options):
        """The free slot is where the upgraded one now stands."""
        for card in self.created:
            for item in options:
                if card.golden and (card.zone, card.slot) == item.spot:
                    return item
        return None

    def _pick_cheaper(self, options):
        for item in options:
            offer = self.offers.get(item.slot)
            if offer and offer.cost < self.cost(item):
                return item
        return None

    def _pick_target(self, options):
        return self._pick_give(options) or options[0]

    def _pick_give(self, options):
        shown = self.stats()
        for item in options:
            card = self.last.get(item.id)
            attack, health = shown[item.id]
            if card and card.attack > attack and card.health > health:
                return item
        return None


def replay(
    turn: list[Message], stock: Stock, run: Run | None = None
) -> Generator[Step, None, ReplayShop | None]:
    """Each action of a recorded turn, with what the engine got wrong. Returns the shop
    as the turn ended, if nothing was."""
    shop, spell_used, final, run = None, False, None, run or Run()
    listed = list(actions(turn))
    at_start = set(listed[1][0].cards) if len(listed) > 1 else set()
    bought, clean = 0, True
    for n, (before, action) in enumerate(listed):
        if n + 1 < len(listed):
            final = listed[n + 1][0]
        else:
            final = None
        if action.kind == "start" and final:
            final = _copy(final)
            for message in action.messages:  # as they were before any changes
                if message.name == "CreateCard" and message["card"].zone == Zone.SHOP:
                    final.cards[message["card"].id] = message["card"]
            learn(run, shop_from(final, stock, ReplayShop))
        if action.kind in ("start", "end turn") or final is None:
            continue
        always_right = shop is not None or n == 1
        name = _name(action, before, stock)
        if shop is None:
            if before.hero and (hero := stock.catalog.get(before.hero.template)):
                if hero.name == "Mihri, King Lion":
                    run.royals_upgraded = before.hero.counter
            shop = shop_from(before, stock, ReplayShop, spell_used, run)
            shop.bought = bought
            for item in shop.items.values():
                item.new = item.zone in OURS and item.id not in at_start
        shop.expect(action.messages)
        move = _move(action, before)
        try:
            if move is None:
                raise LookupError("no such card")
            shop.apply(move)
            sent = {}
            for message in action.messages:
                if message.name == "PresentDiscover":
                    break  # what follows may already include the answer
                if message.name in SENT:
                    sent[message["card"].id] = message["card"]
            problems = shop.wrong + compare(shop, final, sent)
        except (LookupError, AttributeError, StopIteration, ValueError) as error:
            problems = [f"{type(error).__name__}: {error}"]
        bought += action.kind == "buy"
        if name == "Fancy Pants" and action.kind == "pick":
            bought = 0
        if action.kind == "cast":
            spell = stock.catalog.get(before.cards[action.card].template)
            spell_used = spell is not None and not shop_cards.casts_again(spell)
        yield Step(action.kind, name, problems)
        if problems:
            shop = None
            if action.kind == "roll":  # what fights gave may only show now
                learn(run, shop_from(final, stock, ReplayShop))
        else:
            _adopt(shop, final)
        clean = clean and always_right and not problems
    return shop if clean else None


def replay_start(
    last: list[Message], turn: list[Message], stock: Stock
) -> list[str]:
    """What the engine gets wrong between two turns of a game that follow each other.

    Only gold, experience, level and the cards of the shop are compared: the fight in
    between can change our characters.
    """
    *_, (before, _) = actions(last)
    listed = actions(turn)
    _, start = next(listed)
    after, _ = next(listed)
    shop = shop_from(before, stock, ReplayShop)
    shop.health = after.health  # what the fight cost
    shop.expect([m for m in turn[:-1] if m in start.messages])
    shop.next_round()
    problems = [p for p in shop.wrong if p.startswith("no ")]
    ours, theirs = shop.state.player, after.player
    for name in ("gold", "experience", "level"):
        a, b = getattr(ours, name), getattr(theirs, name)
        if a != b:
            problems.append(f"{name}: {a}, not {b}")
    mine, real = shop.state.zone(Zone.SHOP), after.zone(Zone.SHOP)
    for slot in sorted(set(mine) | set(real)):
        a, b = mine.get(slot), real.get(slot)
        if (a and a.template) != (b and b.template):
            names = [stock.catalog[c.template].name if c else None for c in (a, b)]
            problems.append(f"shop {slot}: {names[0]}, not {names[1]}")
    return problems


def replay_fight(
    shop: ReplayShop, fight: Recorded, turn: list[Message], cards: Cards
) -> list[str] | None:
    """What the engines get wrong from the end of one turn to the start of the next,
    with the recorded fight in between. None if the fight itself comes out wrong."""
    fight.monsters = shop.run.monster_attack, 0
    report, game = play_again(fight, shop.stock.catalog, cards)
    if report.problem or report.unknown:
        return None
    listed = actions(turn)
    _, start = next(listed)
    after, _ = next(listed)
    known = set(shop.items)  # what we had is sent again
    news = [m for m in turn[:-1] if m in start.messages]
    shop.expect(
        [m for m in news if m.name != "CreateCard" or m["card"].id not in known]
    )
    won = None if fight.end.winner is None else fight.end.winner == 0
    shop.fought(*game.sides, won, fight.end.damage)
    shop.next_round()
    sent = {c.id: c for c in after.cards.values() if c.zone == Zone.SHOP}
    return shop.wrong + compare(shop, after, sent)


def _usual(gains: list[tuple[int, int]]) -> tuple[int, int]:
    return max(sorted(gains, reverse=True), key=gains.count)


# Their stats say little about what new characters get.
STRANGE = ("Dubly", "Burn Beard", "Shoulder Faeries", "Puff Puff")


def learn(run: Run, shop: Shop) -> None:
    """Read from the first shop of a turn what earlier fights gave to new characters.

    A locked shop still has older cards, so what most of them have counts.
    """
    offers = shop.zone(Zone.SHOP).values()
    plain, monsters, scions = [], [], []
    for item in offers:
        if item.is_character and item.name not in STRANGE:
            given = shop_cards.fresh(shop, item.params)
            gained = item.gained[0] - given[0], item.gained[1] - given[1]
            kind = monsters if item.is_a("Monster") else plain
            (scions if item.name == "Scion of the Storm" else kind).append(gained)
    if everyone := plain or monsters:
        run.offer_bonus = _usual(everyone)
        if plain and monsters:
            run.monster_attack = _usual(monsters)[0] - run.offer_bonus[0]
    puffs = [i.gained for i in offers if i.name == "Puff Puff"]
    if puffs:
        run.puffs = tuple(puffs[0][i] - run.offer_bonus[i] for i in (0, 1))
    for gained in scions:
        run.spells_cast = max(0, gained[1] - run.offer_bonus[1]) // 2
    run.spell_discount = max(
        (
            i.params.cost - i.price
            for i in offers
            if i.price is not None and i.params.type == "Spell"
            if i.price or not shop.is_hero("The Sphinx")  # free, not cheaper
        ),
        default=0,
    )


def _name(action: Action, state: GameState, stock: Stock) -> str | None:
    known = {**state.cards}
    if state.choice:
        known |= {c.id: c for c in state.choice.cards}
    card = known.get(action.card)
    return stock.catalog[card.template].name if card else None


def _move(action: Action, state: GameState) -> Move | None:
    known = dict(state.cards)
    if state.choice:
        known |= {c.id: c for c in state.choice.cards}
    card = known.get(action.card)
    target = known.get(action.target) if action.target not in (None, NO_GUID) else None
    if action.kind in ("buy", "cast", "sell", "move", "pick") and card is None:
        return None
    kind = "reposition" if action.kind == "move" else action.kind
    return Move(kind, (), card, action.zone, action.slot, target)


SHOWN = (
    "golden", "attack", "health", "counter",
    "cost", "movable", "makes_pair", "makes_triple",
)  # fmt: skip
SENT = ("CreateCard", "UpdateCard")
ZONES = (Zone.SHOP, Zone.CHARACTER, Zone.HAND, Zone.TREASURE)


def compare(shop: Shop, wanted: GameState, sent: dict[str, Card]) -> list[str]:
    """What the engine shows differently.

    The server does not always send the shop's cards again when they change, so only
    those that it did send count.
    """
    problems = []
    ours, theirs = shop.state.player, wanted.player
    for field_name in ("gold", "experience", "level", "health"):
        a, b = getattr(ours, field_name), getattr(theirs, field_name)
        if a != b:
            problems.append(f"{field_name}: {a}, not {b}")
    if shop.locked != wanted.shop_locked:
        problems.append("lock")
    if bool(shop.state.choice) != bool(wanted.choice):
        problems.append(f"choice: {wanted.choice and wanted.choice.text}")
    catalog = shop.stock.catalog
    for zone in ZONES:
        mine, real = shop.state.zone(zone), wanted.zone(zone)
        for slot in sorted(set(mine) | set(real)):
            a, b = mine.get(slot), real.get(slot)
            names = [catalog[c.template].name if c else None for c in (a, b)]
            if names[0] != names[1]:
                problems.append(f"{zone.name.lower()} card: {names[0]}, not {names[1]}")
                continue
            if zone == Zone.TREASURE or (zone == Zone.SHOP and b.id not in sent):
                continue
            known = catalog[b.template]
            if zone == Zone.SHOP:
                b = sent[b.id]
            for shown in SHOWN if known.type == "Character" else SHOWN[4:]:
                if getattr(a, shown) != getattr(b, shown):
                    problems.append(
                        f"{zone.name.lower()} {shown} ({names[0]}): "
                        f"{getattr(a, shown)}, not {getattr(b, shown)}"
                    )
    return problems


def _adopt(shop: Shop, wanted: GameState) -> None:
    """Give our cards the ids of the recording."""
    spots = {(c.zone, c.slot): c.id for c in wanted.cards.values()}
    for item in list(shop.items.values()):
        item.id = spots[item.spot]
    shop.items = {item.id: item for item in shop.items.values()}
    if wanted.choice:
        for option, card in zip(shop.picks[0].options, wanted.choice.cards, strict=True):
            option.id = card.id
    shop.show()
