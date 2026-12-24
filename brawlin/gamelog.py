"""Render a decoded session as a readable, turn-by-turn game log.

Lines starting with ">" are the player's actions. Recordings hold only the
server's side, so there they are worked out from what the server did.
"""

from dataclasses import replace

from typing import Iterator

from .catalog import CardParams
from .protocol import NO_GUID, Card, Message, Zone
from .session import Event, Session


PUT_BACK = " (put back)"

# Messages that can appear between the new shop cards of one roll.
ROLL_MESSAGES = {"CreateCard", "UpdateCard", "PlayFX", "PlayVO"}


class GameLog:
    def __init__(self, session: Session, catalog: dict[int, CardParams] | None = None):
        self.session, self.catalog = session, catalog or {}
        self.cards: dict[str, Card] = {}
        self.shop: dict[str, Card] = {}
        self.me = ""
        self.names: dict[str, str] = {}
        self.gold = 0
        self.phase = ""
        self.index = 0
        self.choices: set[str] = set()

    def lines(self) -> Iterator[str]:
        for index, event in enumerate(self.session.events):
            self.index = index
            time = " " * 7 if event.time is None else f"{event.time:7.2f}"
            handler = getattr(self, f"_{event.message.name.lower()}", None)
            if not event.from_server:
                text = self._command(event.message) + self._put_back(event.message)
            else:
                text = handler(event.message) if handler else None
            if text:
                yield f"{time}  {text}"
            if self._shop_settled(index, event):
                shop = sorted(self.shop.values(), key=lambda card: card.slot)
                yield f"{time}    shop: " + ", ".join(
                    f"{self._card(card.id)} ({card.cost}g)" for card in shop
                )

    def _shop_settled(self, index: int, event: Event) -> bool:
        """True on the last new shop card of a roll."""
        if not self._new_shop_card(event):
            return False
        for later in self.session.events[index + 1 :]:
            if self._new_shop_card(later):
                return False
            if later.message.name not in ROLL_MESSAGES:
                break
        return True

    def _nearby(self, step: int) -> Message | None:
        """The next (1) or previous (-1) message, ignoring effects."""
        events, index = self.session.events, self.index + step
        while 0 <= index < len(events):
            message = events[index].message
            if message.name not in ("PlayFX", "PlayVO"):
                return message
            index += step
        return None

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

    def _put_back(self, message: Message) -> str:
        """The server answers a refused or pointless move by undoing it."""
        card = self.cards.get(message.fields.get("card", ""))
        if message.name != "MoveCard" or card is None:
            return ""
        for later in self.session.events[self.index + 1 :]:
            answer = later.message
            if not later.from_server:
                break
            if answer.name == "MoveCard" and answer["card"] == card.id:
                back = (answer["zone"], answer["slot"]) == (card.zone, card.slot)
                return PUT_BACK if back else ""
        return ""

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
        if message.fields.get("skip"):
            return "> skip the choice"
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
        self.choices = {card.id for card in message["choices"]}
        names = ", ".join(self._name(card.template) for card in message["choices"])
        return f"{message['text']}: {names}"

    def _entershopphase(self, message: Message) -> str:
        player = message["player"]
        self.me, self.names[player.id] = player.id, player.name
        self.gold = player.gold
        self.phase = "shop"
        hero = ""
        if message["round"] == 1 and player.hero_template is not None:
            hero = f"playing {self._name(player.hero_template)}, "
        return (
            f"=== Round {message['round']} === {hero}health {player.health}, "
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

    def _createcard(self, message: Message) -> str | None:
        card = message["card"]
        self._see(card)
        if card.id in self.choices:
            self.choices = set()
            if self._deriving():
                return f"> take {self._card(card.id)}"
        return None

    def _updatecard(self, message: Message) -> None:
        self._see(message["card"])

    def _removecard(self, message: Message) -> str | None:
        self.shop.pop(message["card"], None)
        card, following = self.cards.get(message["card"]), self._nearby(1)
        owned = card and card.zone in (Zone.HAND, Zone.CHARACTER)
        refunded = following and following.name == "ModifyGold"
        if self._deriving() and owned and refunded:
            return f"> sell {self._card(message['card'])}"
        return None

    def _movecard(self, message: Message) -> str | None:
        card = self.cards.get(message["card"])
        if card is None:
            return None
        text = None
        if self._deriving() and self._is_player_move(message, card):
            stays = (card.zone, card.slot) == (message["zone"], message["slot"])
            text = self._command(message) + (PUT_BACK if stays else "")
        self._see(replace(card, zone=message["zone"], slot=message["slot"]))
        return text

    def _is_player_move(self, message: Message, card: Card) -> bool:
        previous = self._nearby(-1)
        if message["zone"] == Zone.SPELL:
            return False  # part of casting
        if card.zone == Zone.SHOP:
            # Bought cards are paid for first; spells can also hand them out.
            return previous is not None and previous.name == "ModifyGold"
        pushed_out = (
            previous is not None
            and previous.name == "MoveCard"
            and previous["card"] != card.id
            and (previous["zone"], previous["slot"]) == (card.zone, card.slot)
        )
        return not pushed_out

    def _castspell(self, message: Message) -> str | None:
        return self._command(message) if self._deriving() else None

    def _roll(self, message: Message) -> str | None:
        # A spell can roll the shop too; only a paid roll follows a gold change.
        previous = self._nearby(-1)
        if self._deriving() and previous and previous.name == "ModifyGold":
            return "> roll"
        return None

    def _updatelocked(self, message: Message) -> str | None:
        if not self._deriving():
            return None
        return "> lock shop" if message["locked"] else "> unlock shop"

    def _deriving(self) -> bool:
        return self.session.is_recording and self.phase == "shop"

    def _enterbrawlphase(self, message: Message) -> str:
        self.phase = "brawl"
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
        # player.place is the standing before the last brawl, not the result.
        return f"=== Game over === placement {message['placement']}"
