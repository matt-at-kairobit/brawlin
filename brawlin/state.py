"""The current state of a game, built up from the server's messages.

    state = GameState()
    for message in game.poll(0.1):
        state.apply(message)
    game.send(protocol.move_card(state.shop[3].id, Zone.CHARACTER, 0))

Each zone is a dict of slot -> Card, in slot order. Empty slots are absent.
Card.movable is the server's word on whether we can use a card right now.
"""

from dataclasses import dataclass, replace
from enum import Enum

from .protocol import Card, Message, Player, Zone


class Phase(Enum):
    LOBBY = "lobby"  # connected, nothing to do yet
    HERO = "hero"  # choosing a hero
    SHOP = "shop"
    BRAWL = "brawl"
    OVER = "over"


@dataclass(frozen=True)
class Choice:
    """A pick the server is waiting for: a hero, a treasure or a card."""

    text: str
    can_skip: bool
    skip_value: int  # gold paid for skipping
    cards: tuple[Card, ...]  # only those we may pick
    replaceable: tuple[Card, ...] = ()
    not_owned: tuple[Card, ...] = ()  # heroes that would have to be bought


class GameState:
    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self.phase = Phase.LOBBY
        self.round = 0
        self.me = ""  # our player id, known from the first shop phase
        self.players: dict[str, Player] = {}  # everyone, us included
        self.next_opponent = ""
        self.gold_per_turn = 0
        self.shop_locked = False
        self.moves_left: int | None = None  # this round, if someone counts them
        self.choice: Choice | None = None
        self.placement: int | None = None  # final result
        self.heroes: dict[str, Card] = {}  # by player id, once seen
        self.cards: dict[str, Card] = {}  # ours and the shop's, by id
        self.combat: dict[str, Card] = {}  # both sides' copies in this brawl
        self._replacing = False  # a treasure is making room for a new one

    @property
    def player(self) -> Player | None:
        """Us: health, gold, level, experience and so on."""
        return self.players.get(self.me)

    @property
    def gold(self) -> int:
        return self.player.gold if self.player else 0

    @property
    def health(self) -> int:
        return self.player.health if self.player else 0

    @property
    def level(self) -> int:
        return self.player.level if self.player else 0

    @property
    def shop(self) -> dict[int, Card]:
        return self.zone(Zone.SHOP)

    @property
    def board(self) -> dict[int, Card]:
        return self.zone(Zone.CHARACTER)

    @property
    def hand(self) -> dict[int, Card]:
        return self.zone(Zone.HAND)

    @property
    def treasures(self) -> dict[int, Card]:
        return self.zone(Zone.TREASURE)

    @property
    def hero(self) -> Card | None:
        return self.heroes.get(self.me)

    def zone(self, zone: Zone) -> dict[int, Card]:
        found = (card for card in self.cards.values() if card.zone == zone)
        return {card.slot: card for card in sorted(found, key=lambda c: c.slot)}

    def find(self, guid: str) -> Card | None:
        """Any card on the table, including heroes and combat copies."""
        for cards in (self.cards, self.combat):
            if guid in cards:
                return cards[guid]
        return next((h for h in self.heroes.values() if h.id == guid), None)

    def apply(self, message: Message) -> None:
        """Update from one server message. Ones that change nothing are fine."""
        handler = getattr(self, f"_on_{message.name.lower()}", None)
        if handler:
            handler(message)

    # Phases

    def _on_connectioninfo(self, message: Message) -> None:
        # Also sent when rejoining a game, followed by everything we need.
        self._reset()

    def _on_presentherodiscover(self, message: Message) -> None:
        self.phase = Phase.HERO
        cards = tuple(c["card"] for c in message["choices"] if c["owned"])
        others = tuple(c["card"] for c in message["choices"] if not c["owned"])
        self.choice = Choice(message["text"], message["can_skip"], 0, cards, (), others)

    def _on_entershopphase(self, message: Message) -> None:
        player = message["player"]
        self.phase, self.round = Phase.SHOP, message["round"]
        self.me, self.players[player.id] = player.id, player
        self.gold_per_turn = message["gold_per_turn"]
        self.next_opponent = message["next_opponent"]
        self.shop_locked = False
        if self.hero is None and self.choice:
            # The hero we picked is not sent again, only named.
            for card in self.choice.cards + self.choice.not_owned:
                if card.id == player.hero_id:
                    self.heroes[self.me] = card
        self.choice = None
        # The server now sends every card we own again, so start clean.
        self.cards, self.combat = {}, {}

    def _on_enterbrawlphase(self, message: Message) -> None:
        self.phase = Phase.BRAWL
        self.choice = None
        self.combat = {}

    def _on_enterresultsphase(self, message: Message) -> None:
        self.phase = Phase.OVER
        self.choice = None
        self.placement = message["placement"]

    # Players

    def _on_addplayer(self, message: Message) -> None:
        self.players[message["player"].id] = message["player"]

    def _change(self, message: Message, field: str) -> None:
        player = self.players.get(message["player"])
        if player:
            value = getattr(player, field) + message["change"]
            self.players[player.id] = replace(player, **{field: value})

    def _on_modifygold(self, message: Message) -> None:
        self._change(message, "gold")
        if message["player"] != self.me:
            return
        # Skipping a choice pays its skip value. Losing a treasure to make room
        # can also pay, but then the new one is still on its way.
        choice = self.choice
        if choice and choice.can_skip and not self._replacing:
            if message["change"] == choice.skip_value:
                self.choice = None

    def _on_modifyxp(self, message: Message) -> None:
        self._change(message, "experience")

    def _on_modifylevel(self, message: Message) -> None:
        self._change(message, "level")

    def _on_modifynextlevelxp(self, message: Message) -> None:
        player = self.players.get(message["player"])
        if player:
            self.players[player.id] = replace(
                player, next_level_experience=message["value"]
            )

    # Cards

    def _on_createcard(self, message: Message) -> None:
        card = message["card"]
        if self.choice and self.phase is Phase.SHOP:
            # A new hero gets a new id, so compare the kind of card instead.
            key = "template" if card.zone == Zone.HERO else "id"
            if getattr(card, key) in {getattr(c, key) for c in self.choice.cards}:
                self.choice = None
        self._store(card)

    def _on_updatecard(self, message: Message) -> None:
        self._store(message["card"])

    def _store(self, card: Card) -> None:
        if card.zone == Zone.HERO:
            self._store_hero(card)
        elif self.phase is Phase.BRAWL:
            self.combat[card.id] = card
        elif card.player == self.me and card.zone != Zone.SPELL:
            self.cards[card.id] = card  # cards in the spell zone are spent

    def _store_hero(self, card: Card) -> None:
        self.heroes[card.player] = card
        player = self.players.get(card.player)
        if player:
            self.players[player.id] = replace(
                player,
                health=card.health - card.damage,
                hero_id=card.id,
                hero_template=card.template,
            )

    def _on_removecard(self, message: Message) -> None:
        if self.choice:
            replaceable = {card.id for card in self.choice.replaceable}
            self._replacing |= message["card"] in replaceable
        cards = self.combat if self.phase is Phase.BRAWL else self.cards
        cards.pop(message["card"], None)

    def _on_death(self, message: Message) -> None:
        self.combat.pop(message["card"], None)

    def _on_brawlcomplete(self, message: Message) -> None:
        # The new health may follow as a hero update, which then replaces this.
        loser = self.players.get(message["loser"])
        if loser and not message["draw"]:
            health = loser.health - message["damage"]
            self.players[loser.id] = replace(loser, health=health)

    def _on_movecard(self, message: Message) -> None:
        card = self.cards.get(message["card"])
        if card:
            moved = replace(card, zone=message["zone"], slot=message["slot"])
            self.cards[card.id] = moved

    def _on_castspell(self, message: Message) -> None:
        self.cards.pop(message["card"], None)

    # Shop

    def _on_presentdiscover(self, message: Message) -> None:
        self._replacing = False
        self.choice = Choice(
            message["text"],
            message["can_skip"],
            message["skip_value"],
            tuple(message["choices"]),
            tuple(message["replace_choices"]),
        )

    def _on_updatelocked(self, message: Message) -> None:
        self.shop_locked = message["locked"]
