"""Render a decoded session as a readable, turn-by-turn game log."""

from typing import Iterator

from .catalog import CardParams
from .protocol import NO_GUID, Card, Message, Zone
from .session import Event, Session


class GameLog:
    def __init__(self, session: Session, catalog: dict[int, CardParams] | None = None):
        self.session, self.catalog = session, catalog or {}
        self.cards: dict[str, Card] = {}
        self.shop: dict[str, Card] = {}
        self.me = ""
        self.names: dict[str, str] = {}
        self.gold = 0

    def lines(self) -> Iterator[str]:
        for index, event in enumerate(self.session.events):
            handler = getattr(self, f"_{event.message.name.lower()}", None)
            if not event.from_server:
                text = self._command(event.message)
            else:
                text = handler(event.message) if handler else None
            if text:
                yield f"{event.time:7.2f}  {text}"
            if self._shop_settled(index, event):
                shop = sorted(self.shop.values(), key=lambda card: card.slot)
                yield f"{event.time:7.2f}    shop: " + ", ".join(
                    f"{self._card(card.id)} ({card.cost}g)" for card in shop
                )

    def _shop_settled(self, index: int, event: Event) -> bool:
        """True on the last new shop card of a roll."""
        if not self._new_shop_card(event):
            return False
        for later in self.session.events[index + 1 :]:
            if self._new_shop_card(later):
                return False
            if later.time - event.time > 0.05 or not later.from_server:
                break
        return True

    @staticmethod
    def _new_shop_card(event: Event) -> bool:
        message = event.message
        return message.name == "CreateCard" and message["card"].zone == Zone.SHOP

    def _name(self, template: int) -> str:
        known = self.catalog.get(template)
        return known.name if known else f"#{template}"

    def _card(self, guid: str) -> str:
        card = self.cards.get(guid)
        if card is None:
            return guid[:6]
        name = ("golden " if card.golden else "") + self._name(card.template)
        known = self.catalog.get(card.template)
        if card.zone == Zone.HERO:
            return f"{name} (hero)"
        if known is None or known.type == "Character":
            return f"{name} {card.attack}/{card.health - card.damage}"
        return name

    def _player(self, player: str) -> str:
        return "me" if player == self.me else self.names.get(player, player).strip()

    def _see(self, card: Card) -> None:
        self.cards[card.id] = card
        self.shop.pop(card.id, None)
        if card.zone == Zone.SHOP:
            self.shop[card.id] = card

    # Client commands

    def _command(self, message: Message) -> str:
        if message.name == "MoveCard":
            card = self.cards.get(message["card"])
            verb = {Zone.SHOP: "buy", Zone.HAND: "play"}.get(card and card.zone, "move")
            where = f"{message['zone'].name.lower()} slot {message['slot']}"
            return f"> {verb} {self._card(message['card'])} to {where}"
        if message.name == "CastSpell":
            target = message["target"]
            on = "" if target == NO_GUID else f" on {self._card(target)}"
            return f"> cast {self._card(message['card'])}{on}"
        if message.name == "Lock":
            return "> lock shop" if message["locked"] else "> unlock shop"
        if "card" in message.fields:
            verbs = {"SellCard": "sell", "SelectChoice": "select"}
            verb = verbs.get(message.name, "confirm")
            return f"> {verb} {self._card(message['card'])}"
        return f"> {message.name.lower()}"

    # Server actions

    def _connectioninfo(self, message: Message) -> str:
        return f"connected, build {message['build']}"

    def _addplayer(self, message: Message) -> None:
        player = message["player"]
        self.names[player.id] = player.name

    def _presentherodiscover(self, message: Message) -> str:
        cards = [choice["card"] for choice in message["choices"]]
        for card in cards:
            self._see(card)
        names = ", ".join(self._name(card.template) for card in cards)
        return f"{message['text']}: {names}"

    def _presentdiscover(self, message: Message) -> str:
        for card in message["choices"]:
            self._see(card)
        names = ", ".join(self._name(card.template) for card in message["choices"])
        return f"{message['text']}: {names}"

    def _entershopphase(self, message: Message) -> str:
        player = message["player"]
        self.me, self.names[player.id] = player.id, player.name
        self.gold = player.gold
        return (
            f"=== Round {message['round']} === health {player.health}, "
            f"gold {player.gold}, level {player.level} "
            f"(xp {player.experience}/{player.next_level_experience}), "
            f"place {player.place}, next opponent "
            f"{self._player(message['next_opponent'])}"
        )

    def _modifygold(self, message: Message) -> str | None:
        if message["player"] != self.me or not message["change"]:
            return None
        self.gold += message["change"]
        return f"  gold {message['change']:+d} -> {self.gold}"

    def _modifylevel(self, message: Message) -> str | None:
        if message["player"] == self.me and message["change"]:
            return f"  level {message['change']:+d}"
        return None

    def _createcard(self, message: Message) -> None:
        self._see(message["card"])

    _updatecard = _createcard

    def _removecard(self, message: Message) -> None:
        self.shop.pop(message["card"], None)

    def _enterbrawlphase(self, message: Message) -> str:
        sides = [p.name.strip() if p else "?" for p in message.fields.values()]
        return f"--- Brawl: {' vs '.join(sides)} ---"

    def _attack(self, message: Message) -> str:
        attacker, defender = message["attacker"], message["defender"]
        return f"  {self._card(attacker)} attacks {self._card(defender)}"

    def _dealdamage(self, message: Message) -> str:
        target, source = message["target"], message["source"]
        return f"    {self._card(target)} takes {message['amount']} from {self._card(source)}"

    def _death(self, message: Message) -> str:
        return f"    {self._card(message['card'])} dies"

    def _brawlcomplete(self, message: Message) -> str:
        if message["draw"]:
            return "Brawl result: draw"
        winner, loser = self._player(message["winner"]), self._player(message["loser"])
        return f"Brawl result: {winner} beat {loser} for {message['damage']}"

    def _enterresultsphase(self, message: Message) -> str:
        return f"=== Game over === place {message['player'].place}"
