"""Checks the fight engine against recorded fights.

    for fight in recorded(messages, catalog):
        report = replay(fight, catalog, cards)
        report.problem       # None if every attack and the end came out the same

The engine plays the fight with the choices chance made in the recording: who began,
who was hit, what was summoned. Before every attack both boards have to be the same.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from .abilities import covered
from .catalog import CardParams
from .fight import Cards, Fight, Fighter, Result, Side, unknown
from .protocol import Card, Message, Zone
from .state import GameState


@dataclass
class Recorded:
    round: int
    me: str
    players: list  # we come first
    cards: list[Card]  # both sides as the fight starts
    events: list[Message]  # what happened, up to BrawlComplete
    monsters: tuple[int, int] = (0, 0)  # Side.monsters, which the server never shows
    hand: list[Card] = field(default_factory=list)  # our characters there

    def side(self, index: int, catalog: dict[int, CardParams]) -> Side:
        player = self.players[index]
        mine = [c for c in self.cards if c.player == player.id and c.template in catalog]

        def of(zone: Zone) -> list[CardParams]:
            return [catalog[c.template] for c in mine if c.zone == zone]

        fighters = [Fighter.of(c, catalog) for c in mine if c.zone == Zone.CHARACTER]
        hero = catalog.get(player.hero_template)
        # Hands stay hidden, so whoever jumped out of one gives it away.
        jumped = [
            Fighter.of(e["card"], catalog)
            for e in self.events
            if e.name == "CreateCard"
            and e["card"].player == player.id
            and e["card"].template in catalog
            and catalog[e["card"].template].name == "Time Flies"
        ]
        treasures, spells = of(Zone.TREASURE), of(Zone.SPELL)
        if hero and hero.name == "Mordred" and index == 0:
            jumped = [Fighter.of(c, catalog) for c in self.hand if c.template in catalog]
            jumped = [f for f in jumped if f.params.type == "Character"]
        given = self.monsters[index]
        royals = sum(c.counter for c in mine if c.zone == Zone.HERO)  # Mihri tells
        return Side(
            fighters, player.level, treasures, spells, hero, jumped, given, royals
        )  # fmt: skip

    @property
    def end(self) -> Result:
        last = self.events[-1]
        attacks = sum(e.name == "Attack" for e in self.events)
        if last["draw"]:
            return Result(None, 0, attacks)
        ids = [player.id for player in self.players]
        return Result(ids.index(last["winner"]), last["damage"], attacks)


def recorded(messages: Iterable[Message]) -> Iterator[Recorded]:
    """The fights among a game's messages."""
    number, me, fight, state = 0, "", None, GameState()
    for message in messages:
        hand = list(state.hand.values()) if message.name == "EnterBrawlPhase" else []
        state.apply(message)
        if message.name == "EnterShopPhase":
            number, me, fight = message["round"], message["player"].id, None
        elif message.name == "EnterBrawlPhase":
            players = [p for p in message.fields.values() if hasattr(p, "hero_template")]
            players.sort(key=lambda p: p.id != me)
            hand.sort(key=lambda card: card.slot)
            fight = Recorded(number, me, players, [], [], hand=hand)
        elif fight and len(fight.players) == 2:
            if message.name == "CreateCard" and not fight.events:
                fight.cards.append(message["card"])
            elif message.name != "Unknown35":
                fight.events.append(message)
            if message.name == "BrawlComplete":
                yield fight
                fight = None


@dataclass
class Report:
    unknown: set[str]  # cards the engine does not play out
    attacks: int = 0  # that came out the same
    problem: str | None = None
    detail: list = field(default_factory=list)


class _Different(Exception):
    pass


class Replay(Fight):
    def __init__(
        self,
        fight: Recorded,
        catalog: dict[int, CardParams],
        cards: Cards,
        ashwood_last: bool,
    ):
        self.ashwood_last = ashwood_last
        super().__init__(cards, fight.side(0, catalog), fight.side(1, catalog))
        self.fight, self.catalog = fight, catalog
        self.owner = {p.id: side for p, side in zip(fight.players, self.sides)}
        self.at = 0  # the event we have got to
        self.seen: set[int] = set()  # events that already decided something
        self.ids: dict[Fighter, str] = {}
        self.board: dict[str, Card] = {}  # as recorded, by id
        self.health: dict[str, int] = {}
        self.gone: set[str] = set()
        for card in fight.cards:
            if card.zone == Zone.CHARACTER:
                self._put(card)
                if card.slot in self.owner[card.player].board:
                    self.ids[self.owner[card.player].board[card.slot]] = card.id

    # The recorded board

    def _put(self, card: Card) -> None:
        self.board[card.id] = card
        self.health[card.id] = card.health

    def _advance(self, end: int) -> None:
        for event in self.fight.events[self.at : end]:
            card = event.fields.get("card")
            if event.name in ("CreateCard", "UpdateCard"):
                # The dead still get updates, for bonuses that come too late.
                if card.zone == Zone.CHARACTER and card.id not in self.gone:
                    self._put(card)
            elif event.name == "DealDamage" and event["target"] in self.health:
                self.health[event["target"]] -= event["amount"]
            elif event.name in ("Death", "RemoveCard"):
                self.board.pop(card, None)
                self.gone.add(card)
        self.at = max(self.at, end)

    def _compare(self) -> None:
        for index, side in enumerate(self.sides):
            player = self.fight.players[index].id
            theirs = {
                c.slot: (self.catalog[c.template].name, c.attack, self.health[c.id])
                for c in self.board.values()
                if c.player == player and c.template in self.catalog
            }
            ours = {f.slot: (f.name, f.attack, f.health) for f in side.alive()}
            if ours != theirs:
                slots = [s for s in range(7) if ours.get(s) != theirs.get(s)]
                kinds = [(ours.get(s), theirs.get(s)) for s in slots]
                raise _Different("board", index, kinds)

    def _name(self, template: int) -> str | None:
        return self.catalog[template].name if template in self.catalog else None

    # Chance, as it was

    def pick(self, why, source, options):
        found = getattr(self, f"_pick_{why}")(source, list(options))
        if found is None:
            raise _Different(why, getattr(source, "name", None), "nothing to go by")
        return found

    def _ahead(self, *names: str) -> Iterator[tuple[int, Message]]:
        for index in range(self.at, len(self.fight.events)):
            event = self.fight.events[index]
            if index not in self.seen and event.name in names:
                yield index, event

    def _by_id(self, options: list, guid: str):
        return next((f for f in options if self.ids.get(f) == guid), None)

    def _pick_first(self, source, options):
        dragons = {
            self.ids.get(f)
            for side in self.sides
            for f in side.alive()
            if f.name == "Lightning Dragon"
        }
        names = {c.id: c.player for c in self.fight.cards}
        for _, event in self._ahead("CreateCard"):
            names[event["card"].id] = event["card"].player
        for _, event in self._ahead("Attack"):
            if event["attacker"] in dragons:
                dragons.discard(event["attacker"])
            elif event["attacker"] in names:
                return self.sides.index(self.owner[names[event["attacker"]]])
        return 0

    def _pick_order(self, side, options):
        player = next(p for p, owned in self.owner.items() if owned is side)
        treasures = {
            c.template: c.id
            for c in self.fight.cards
            if c.zone == Zone.TREASURE and c.player == player
        }
        guids = [
            self.ids.get(o) if isinstance(o, Fighter) else treasures.get(o.uuid)
            for o in options
        ]
        order = [event["source"] for _, event in self._ahead("PlayFX")]

        # Those without an effect to see come first. Ashwood Elm counts health, so
        # there it matters, and we try both.
        def place(option):
            source, guid = option
            if guid in order:
                return 1, order.index(guid)
            late = source.name == "Ashwood Elm"
            return 2 * (late and self.ashwood_last), late

        return min(zip(options, guids), key=place)[0]

    def _pick_target(self, source, options):
        for _, event in self._ahead("Attack"):
            if event["attacker"] != self.ids.get(source):
                who = self.board.get(event["attacker"])
                name = who and (self.catalog[who.template].name, who.slot)
                raise _Different("attacker", (source.name, source.slot), name)
            target = self._by_id(options, event["defender"])
            if target is None and source.name == "Medusa":  # a Statue by now
                gone = (e["card"] for _, e in self._ahead("RemoveCard"))
                found = (self._by_id(options, guid) for guid in gone)
                return next(filter(None, found), None)
            return target
        raise _Different("attacker", (source.name, source.slot), None)

    def _pick_damage(self, source, options):
        for index, event in self._ahead("DealDamage"):
            wanted = self.ids.get(source)
            if wanted is None or event["source"] == wanted:
                if target := self._by_id(options, event["target"]):
                    self.seen.add(index)
                    return target
        return None

    def _pick_give(self, source, options):
        if isinstance(source, str):  # a spell or treasure
            wanted = {
                c.id for c in self.fight.cards if self._name(c.template) == source
            }
        else:
            wanted = {self.ids.get(source)}
        for name in ("PlayFX", "UpdateCard"):
            for index, event in self._ahead(name):
                if name == "UpdateCard":
                    guids = [event["card"].id]
                elif event["source"] in wanted:
                    guids = event["targets"]
                else:
                    continue
                for guid in guids:
                    if target := self._by_id(options, guid):
                        self.seen.add(index)
                        return target
        return None

    def _pick_summon(self, source, options):
        for index, event in self._ahead("CreateCard"):
            card = event["card"]
            if self.owner.get(card.player) is source.side:
                for params in options:
                    if params.uuid == card.template:
                        return params
        return None

    def _pick_transform(self, source, options):
        for index, event in self._ahead("RemoveCard", "CreateCard", "UpdateCard"):
            card = event["card"]
            for option in options:
                guid = self.ids.get(option) if isinstance(option, Fighter) else None
                if guid and guid == card:
                    return option
                if guid is None and getattr(card, "template", None) == option.uuid:
                    return option
        return None

    # Keeping track of who is who

    def _find(self, new: Fighter) -> None:
        found = [
            (event["card"].slot != new.slot, index, event["card"].id)
            for index, event in self._ahead("CreateCard")
            if event["card"].template == new.params.uuid
            and self.owner.get(event["card"].player) is new.side
        ]
        soon = next((i for i, _ in self._ahead("Attack")), len(self.fight.events))
        if found := [f for f in found if f[1] < soon] or found[:1]:
            _, index, self.ids[new] = min(found)
            self.seen.add(index)

    def joined(self, new: Fighter) -> None:
        self._find(new)

    def about_to_hit(self, attacker, target):
        for index, event in self._ahead("Attack"):
            self._advance(index)
            self._compare()
            self.at = index + 1
            for blow in range(index + 1, len(self.fight.events)):
                if self.fight.events[blow].name != "DealDamage":
                    break
                self.seen.add(blow)
            return

    def finish(self) -> None:
        left = [e for _, e in self._ahead("Attack")]
        if left:
            raise _Different("end", "we stopped", f"{len(left)} attacks to go")


def replay(fight: Recorded, catalog: dict[int, CardParams], cards: Cards) -> Report:
    return play_again(fight, catalog, cards)[0]


def replay_game(
    fights: Iterable[Recorded], catalog: dict[int, CardParams], cards: Cards
) -> Iterator[tuple[Recorded, Report]]:
    """All fights of a game in order. What our Chupacabra did in one counts in the next;
    what the others' did stays unknown."""
    ours = 0
    for fight in fights:
        fight.monsters = ours, 0
        report, game = play_again(fight, catalog, cards)
        ours += game.sides[0].spoils.monsters
        yield fight, report


def play_again(
    fight: Recorded, catalog: dict[int, CardParams], cards: Cards
) -> tuple[Report, Replay]:
    """Also the fight as it ended here, for what it leaves behind."""
    first = _replay(fight, catalog, cards, False)
    if not first[0].problem:
        return first
    second = _replay(fight, catalog, cards, True)
    return max(first, second, key=lambda r: (not r[0].problem, r[0].attacks))


def _replay(fight, catalog, cards, ashwood_last: bool) -> tuple[Report, Replay]:
    game = Replay(fight, catalog, cards, ashwood_last)
    summoned = {
        e["card"].template
        for e in fight.events
        if e.name == "CreateCard" and e["card"].template in catalog
    }
    report = Report({catalog[t].name for t in summoned if not covered(catalog[t])})
    report.unknown |= unknown(game.sides[0]) | unknown(game.sides[1])
    try:
        result = game.run()
        game.finish()
        if result != fight.end:
            raise _Different("result", result, fight.end)
    except _Different as problem:
        report.problem, *report.detail = problem.args
    report.attacks = max(game.attacks - (report.problem in ("board", "attacker")), 0)
    return report, game
