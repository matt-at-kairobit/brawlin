"""What to do in the shop: buy, cast, roll, sell, lock or end the turn.

    policy = ShopPolicy(catalog)
    move = policy.choose(state, legal_moves(state, catalog))

Gold does not carry over and levels cannot be bought, so the question is only what
the next gold is best spent on. Every purchase, spell and roll gets a value on one
scale and the highest wins. The weights in habits.json describe what our own player did
in recorded games: see docs/shop.md.
"""

import json
import random
import re
from collections import Counter
from collections.abc import Callable
from copy import copy
from dataclasses import replace
from pathlib import Path

from .catalog import CardParams
from .evaluate import BOARD_SIZE, Evaluator, plain_text, tribes_needed
from .moves import HAND_SLOTS, Move, legal_moves
from .protocol import Card, Zone
from .state import GameState

HABITS = json.loads(Path(__file__).with_name("habits.json").read_text("utf-8"))
WEIGHTS: dict[str, float] = HABITS["weights"]
# TierMaker lists for levels 2 to 4: points for S, A, B, C and D.
TIER_POINTS = dict(zip("SABCD", (2, 1, 0, -1, -2), strict=True))
# Our player's typical strength at the end of rounds 1, 2, 3...
USUAL_STRENGTH: list[float] = HABITS["strength"]
TIERS = {
    name: TIER_POINTS[tier] for tier, names in HABITS["tiers"].items() for name in names
}

LAST_ROUND = 12  # from here on the round makes no difference
QUEST_ENDS = 16  # the round from which a new quest is worth nothing
TIERS_END = 4  # our level from which the tier lists no longer count
UPGRADE = 0.5  # gain, compared with a typical card on our board, that is worth buying
DECENT = 1.0  # the value such an upgrade needs, so not a card our player avoids
LOW_HEALTH = 15  # one bad loss from the end
LAST_CHANCE = 0.1  # the same when health is low and a roll would leave too little gold
GAPS = 2  # with this many empty slots, characters come before anything else

# Stats a character gains for good every round, as measured in our player's games, and
# for how many rounds we count them when buying it: with one, as often as our player.
GROWS = {"Happy Little Tree": 2, "Wizard's Familiar": 2, "Spell Weaver": 2}
GROWS_FOR = 1

# Which card we would miss: the lowest total is sold.
KEEP_STRENGTH = 0.14
KEEP_LEVEL = 0.5
KEEP_PAIR = 1.75
KEEP_ON_BOARD = 1.75
KEEP_TRIBE = 0.2  # for each other character of its tribe on the board

# What a card must offer beyond its level to lock the shop for it.
LOCK_EARLY = 2.2  # a pair or a quest
LOCK = 4.0  # a triple
EARLY = 4  # rounds

SALE = 1  # gold for selling most characters
BETTER = 0.5  # strength a swap from the hand must gain
BACK_ROW = (5, 4, 6)
_RESALE = re.compile(r"\bI sell for (\d+) Gold")
_HURTS_US = re.compile(r"\bTake (\d+) damage")
_GOLD = re.compile(r"\+(\d+) Gold\b")
# Works only while it lives, so it hides behind the others.
FRAGILE = {"Darkwood Creeper"}
CONSUMES = ("Devour", "Swallow")
RECRUITS = "Get a random character from the shop"
DISCOUNT = "Reduce the cost of all characters in the shop"


class ShopPolicy:
    evaluator = Evaluator

    def __init__(
        self,
        catalog: dict[int, CardParams],
        rng: random.Random | None = None,
        weights: dict[str, float] | None = None,
    ):
        """`weights` are changes to the usual ones, for trying them out."""
        self.catalog = catalog
        self.weights = WEIGHTS | (weights or {})
        self.rate = self.evaluator(catalog)
        self.rng = rng or random.Random()
        self._round = 0
        # Cards moved from the hand this round, with the board they were moved to.
        self._played: dict[str, set[str]] = {}
        self._arranged: set[str] = set()  # cards moved to a better row this round

    def choose(self, state: GameState, moves: list[Move]) -> Move:
        """The best of these legal moves."""
        if state.choice:
            return self._pick(state, moves)
        if state.round != self._round:
            self._round, self._played, self._arranged = state.round, {}, set()
        if move := self._play_from_hand(state, moves):
            return move
        values = self.values(state, moves)
        if values:
            best = max(values, key=lambda option: option[0])[1]
            if best.kind != "roll" or not self._saving_for_triple(state):
                return best
        return self._finish(state, moves)

    def values(self, state: GameState, moves: list[Move]) -> list[tuple[float, Move]]:
        """The ways to spend gold, with their values.

        A purchase that needs a sale first appears as that sale.
        """
        found, casts = [*self._buys(state, moves)], [*self._casts(state, moves)]
        buys = [(value, move) for value, move, _ in found]
        if buys and BOARD_SIZE - len(state.board) >= GAPS:
            return buys + [(v, m) for v, m in casts if self._costs_nobody(state, m)]
        if self._behind(state) and (upgrades := self._upgrades(state, found, casts)):
            return upgrades
        options = buys + casts
        for move in moves:
            if move.kind == "roll":
                late = self.weights["roll round"] * _progress(state)
                value = self.weights["roll"] + late
                if any(
                    c.cost > state.gold and (c.makes_pair or c.makes_triple)
                    for c in self._characters(state.shop)
                ):
                    value += self.weights["roll wanted"]
                options.append((value, move))
        return options

    def _costs_nobody(self, state: GameState, cast: Move) -> bool:
        """Whether a spell leaves us as many new characters as without it."""
        text, price = self._text(cast.card), cast.card.cost
        if not price or text.startswith((RECRUITS, DISCOUNT)):
            return True
        costs = [card.cost for card in self._characters(state.shop)]
        return _count(costs, state.gold - price) == _count(costs, state.gold)

    def _discount_pays(self, state: GameState, spell: Card) -> bool:
        """Whether cheaper characters get us more of them by the end of next round.

        What we cannot afford now waits in the locked shop, still cheaper.
        """
        costs = sorted(card.cost for card in self._characters(state.shop))
        room = self._room(state)
        later = state.gold_per_turn + 1
        now = _count(costs, state.gold)
        without = now + _count(costs, later)  # a new shop, probably like this one
        cheaper = [max(cost - 1, 0) for cost in costs]
        first = _count(cheaper, state.gold - spell.cost)
        left = cheaper[first:]
        second = _count(left, later)
        rest = later - sum(left[:second])
        with_it = first + second + _count(costs, rest)
        return min(with_it, room) > min(without, room)

    @staticmethod
    def _room(state: GameState) -> int:
        """How many more characters we can hold."""
        return BOARD_SIZE + len(HAND_SLOTS) - len(state.board) - len(state.hand)

    def _behind(self, state: GameState) -> bool:
        """Whether we cannot afford to wait for something better."""
        usual = USUAL_STRENGTH[min(state.round, len(USUAL_STRENGTH)) - 1]
        strength = self.rate.board(state.board.values())
        return state.health <= LOW_HEALTH or strength < usual

    def _upgrades(self, state: GameState, buys: list, casts: list) -> list:
        """What makes us stronger right now, and free spells if anything does."""
        enough = UPGRADE * self._usual(state)

        def helps(move: Move) -> bool:
            return (self.rate.spell_gain(move.card, state, move.target) or 0) >= enough

        found = [(v, m) for v, m, gain in buys if gain >= enough and v >= DECENT]
        found += [(v, m) for v, m in casts if m.card.cost and helps(m)]
        if not found and state.health <= LOW_HEALTH:
            # Not worth buying first, but better than rolling the gold away.
            least = LAST_CHANCE * self._usual(state)
            found = [
                (gain, m)
                for _, m, gain in buys
                if gain >= least and m.kind == "buy" and m.card.cost >= state.gold
            ]
        if not found:
            return []
        found += [(v, m) for v, m, gain in buys if gain < enough and m.card.makes_triple]
        return found + [
            (v, m)
            for v, m in casts
            if not m.card.cost or self._text(m.card).startswith(RECRUITS)
        ]

    # Buying and selling

    def _buys(self, state: GameState, moves: list[Move]):
        """Each purchase: its value, the move and the strength it adds."""
        usual = self._usual(state)
        full = len(state.board) >= BOARD_SIZE and len(state.hand) >= len(HAND_SLOTS)
        for card in self._characters(state.shop):
            value = self._price(card, state) + self.appeal(card, state)
            gain = self.rate.gain(card, state)
            grows = GROWS_FOR * GROWS.get(self.catalog[card.template].name, 0)
            value += self.weights["strength"] * (gain + grows) / usual
            places = {
                (m.zone, m.slot): m
                for m in moves
                if m.kind == "buy" and m.card.id == card.id
            }
            if move := self._place(card, state, places):
                yield value, move, gain
                continue
            others = [c for c in state.hand.values() if c.template != card.template]
            if card.makes_triple:  # worth selling the rest of the hand for
                needed = 0 < card.cost - state.gold <= SALE * len(others)
            else:
                needed = full and card.cost <= state.gold + SALE
            if needed and (sale := self._sale(state, moves, keep=card)):
                yield value + self.weights["must sell"], sale, gain

    def _price(self, card: Card, state: GameState) -> float:
        """What a character's level and cost say about it."""
        level = self.catalog[card.template].level
        value = self.weights["level"] * level + self.weights["cost"] * card.cost
        return value + self.weights["level early"] * level * (state.level < TIERS_END)

    def appeal(self, card: Card, state: GameState) -> float:
        """What makes a character better or worse than others of its level."""
        params = self.catalog[card.template]
        value = HABITS["characters"].get(params.name, 0.0)
        if state.level < TIERS_END:
            # Later our player buys Golden Chickens only to sell them again.
            value = HABITS["characters below level 4"].get(params.name, value)
            value += self.weights["tier"] * TIERS.get(params.name, 0)
        value += self.weights["pair"] * card.makes_pair
        value += self.weights["triple"] * card.makes_triple
        # Good and Evil are on nearly every card, so sharing them says little.
        others = [self.rate.unit(c).tribes for c in self._characters(state.board)]
        tribes = self.rate.unit(card).tribes - {"Good", "Evil"}
        shared = max((sum(t in o for o in others) for t in tribes), default=0)
        value += self.weights["tribe"] * shared
        if "Quest:" in plain_text(params.text):
            needed = tribes_needed(params.text)
            if not needed or any(needed & tribes for tribes in others):
                value += self.weights["quest"] * max(0, 1 - state.round / QUEST_ENDS)
        return value

    def _place(self, card: Card, state: GameState, places: dict) -> Move | None:
        """Into a free slot, on the board if there is one."""
        front, back = range(4), BACK_ROW
        hides = self._shelter(card) > 1
        for slot in (*back, *front) if hides else (*front, *back):
            if slot not in state.board and (Zone.CHARACTER, slot) in places:
                return places[Zone.CHARACTER, slot]
        for slot in HAND_SLOTS:
            if slot not in state.hand and (Zone.HAND, slot) in places:
                return places[Zone.HAND, slot]
        # Completes a triple with no room: into the hand, where the three merge.
        return places.get((Zone.HAND, 0)) or next(iter(places.values()), None)

    def _sale(self, state: GameState, moves: list[Move], keep: Card) -> Move | None:
        """Selling the character we would miss the least, but no copy of `keep`."""
        sales = [
            m for m in moves
            if m.kind == "sell" and self._is(m.card, "Character")
            and m.card.template != keep.template
        ]  # fmt: skip
        worth = self._worth(state)
        return min(sales, key=lambda m: worth(m.card), default=None)

    def _worth(self, state: GameState) -> Callable[[Card], float]:
        """How much we would miss each character we own."""
        board = [self.rate.unit(c) for c in self._characters(state.board)]
        tribes = Counter(tribe for unit in board for tribe in unit.tribes)
        owned = [*self._characters(state.board), *self._characters(state.hand)]
        copies = Counter(card.template for card in owned if not card.golden)
        usual = self._usual(state)

        def worth(card: Card) -> float:
            unit, here = self.rate.unit(card), card.zone == Zone.CHARACTER
            value = KEEP_STRENGTH * self.rate.character(unit, board) / usual
            value += KEEP_LEVEL * unit.params.level + KEEP_ON_BOARD * here
            value += KEEP_PAIR * (copies[card.template] > 1)
            if found := _RESALE.search(plain_text(unit.params.text)):
                value += self.weights["cost"] * (int(found[1]) - SALE)
            shared = [tribes[t] - here for t in unit.tribes - {"Good", "Evil"}]
            return value + KEEP_TRIBE * max(shared, default=0)

        return worth

    # Spells

    def _casts(self, state: GameState, moves: list[Move]):
        """One option for each spell, at its best target."""
        spells: dict[str, list[Move]] = {}
        for move in moves:
            if move.kind == "cast":
                spells.setdefault(move.card.id, []).append(move)
        loved = any(
            "spell" in self._text(card) for card in self._characters(state.board)
        )
        for casts in spells.values():
            card, text = casts[0].card, self._text(casts[0].card)
            if text.startswith(DISCOUNT) and not self._discount_pays(state, card):
                continue
            if text.startswith(RECRUITS) and not self._room(state):
                continue
            if hurts := _HURTS_US.search(text):
                value = self._worth_the_pain(state, card, int(hurts[1]))
                if value is not None:
                    yield value, casts[0]
                continue
            if not (move := self._aim(state, casts)):
                continue
            if text.startswith(CONSUMES) and move.target and (
                move.target.zone == Zone.CHARACTER
            ):  # fmt: skip
                continue  # nothing to spare
            value = self.weights["cast"] + self.weights["cast round"] * _progress(state)
            value += HABITS["spells"].get(self.catalog[card.template].name, 0.0)
            value += self.weights["cast loved"] * loved
            value += self.weights["cast xp"] * ("XP" in text)
            free = card.cost == 0 and "another spell" in text
            value += self.weights["cast free"] * free
            yield value, move

    def _worth_the_pain(
        self, state: GameState, spell: Card, damage: int
    ) -> float | None:
        """The value of gold paid for with health, or None if it is not worth it.

        It is when the gold buys a character we want most of all, and could not
        afford without it. Never when our health is low.
        """
        gives = _GOLD.search(self._text(spell))
        if not gives or state.health - damage <= LOW_HEALTH:
            return None
        richer = copy(state)
        gold = state.gold - spell.cost + int(gives[1])
        richer.players = state.players | {state.me: replace(state.player, gold=gold)}
        richer.cards = {
            card.id: replace(card, movable=card.cost <= gold)
            if card.zone == Zone.SHOP
            else card
            for card in state.cards.values()
            if not self._is(card, "Spell")  # only one can be cast
        }
        options = self.values(richer, legal_moves(richer, self.catalog))
        if not options:
            return None
        value, best = max(options, key=lambda option: option[0])
        if best.kind != "buy" or best.card.cost <= state.gold:
            return None
        return value

    def _aim(self, state: GameState, casts: list[Move]) -> Move | None:
        """The best target: whoever gains most, or whom we would miss least.

        None if every target would lose by it.
        """
        text = self._text(casts[0].card)
        aimed = [m for m in casts if m.target and self._is(m.target, "Character")]
        if not aimed:
            return casts[0]
        if text.startswith("Transform") or ". Transform" in text:
            return self._aim_transform(state, aimed)
        if text.startswith(CONSUMES):
            worth = self._worth(state)
            return min(aimed, key=lambda m: worth(m.target))

        def benefit(move: Move) -> tuple[bool, float, float]:
            gain = self.rate.spell_gain(move.card, state, move.target)
            strength = self.rate.character(self.rate.unit(move.target))
            return move.target.zone == Zone.CHARACTER, gain or 0, strength

        return max(aimed, key=benefit)

    def _aim_transform(self, state: GameState, casts: list[Move]) -> Move | None:
        """Only a character that is worse than what it probably becomes."""
        owned = [*self._characters(state.board), *self._characters(state.hand)]
        copies = Counter(card.template for card in owned if not card.golden)
        brief = "this brawl" in self._text(casts[0].card)
        best, best_gain = None, 0.0
        for move in casts:
            if copies[move.target.template] > 1:
                continue  # half of a pair
            if brief and move.target.zone != Zone.CHARACTER:
                continue
            gain = self.rate.transform_gain(move.card, state, move.target)
            if gain is not None and gain > best_gain:
                best, best_gain = move, gain
        return best

    # The board. Good positions are not considered here.

    def _play_from_hand(self, state: GameState, moves: list[Move]) -> Move | None:
        """Fill an empty slot, or replace a weaker character on the board."""
        best, best_gain = None, BETTER
        full = len(state.board) >= BOARD_SIZE
        board = {card.id for card in state.board.values()}
        for card in self._characters(state.hand):
            # Stats change with the position, so do not swap forever. A slot that
            # was emptied since may be filled with a card played before.
            if card.id in self._played and (full or self._played[card.id] == board):
                continue
            places = {
                (m.zone, m.slot): m
                for m in moves
                if m.kind == "play" and m.card.id == card.id
            }
            if not full:
                gain, move = self.rate.gain(card, state), None
                if places:
                    move = self._place(card, state, places)
                gain = max(gain, 2 * BETTER)  # an empty slot is never better
            else:
                gain, slot = self.rate.swap(card, state)
                move = places.get((Zone.CHARACTER, slot))
            if move and gain > best_gain:
                best, best_gain = move, gain
        if best:
            self._played[best.card.id] = board
        return best

    # The end of the turn

    def _saving_for_triple(self, state: GameState) -> bool:
        return any(card.makes_triple for card in self._characters(state.shop))

    def _finish(self, state: GameState, moves: list[Move]) -> Move:
        """Tidy the board, lock a shop worth keeping, then end the turn."""
        if move := self._arrange(state, moves):
            return move
        by_kind = {move.kind: move for move in moves}
        if not state.shop_locked and "lock" in by_kind:
            enough = LOCK_EARLY if state.round <= EARLY else LOCK
            has_room = len(state.board) < BOARD_SIZE
            for card in self._characters(state.shop):
                cheap = card.cost < self.catalog[card.template].cost
                if self.appeal(card, state) >= enough or (cheap and has_room):
                    return by_kind["lock"]
        return by_kind.get("end turn") or self.rng.choice(moves)

    def _shelter(self, card: Card) -> int:
        """How much a character belongs in the back row."""
        params = self.catalog[card.template]
        if "Support" in params.keywords:
            return 3  # does nothing anywhere else
        if params.name in FRAGILE:
            return 2
        return int("Ranged" in params.keywords)

    def _arrange(self, state: GameState, moves: list[Move]) -> Move | None:
        """Move a character to the back row, in place of one that needs it less."""

        def rank(card: Card) -> tuple[int, int]:
            return self._shelter(card), card.attack

        board = {card.slot: card for card in self._characters(state.board)}
        front = [card for slot, card in board.items() if slot not in BACK_ROW]
        back = {slot: board.get(slot) for slot in BACK_ROW}
        for card in sorted(front, key=rank, reverse=True):
            if card.id in self._arranged:
                continue  # it was refused
            free = [slot for slot, other in back.items() if other is None]
            others = [other for other in back.values() if other]
            # The one that needs it least; of those that do not, the strongest.
            out = min(
                others,
                key=lambda c: (
                    self._shelter(c),
                    c.attack if self._shelter(c) else -c.attack - c.health,
                ),
                default=None,
            )
            if free and self._shelter(card):
                slot = free[0]
            elif out and self._shelter(card) > self._shelter(out):
                slot = out.slot
            else:
                continue
            for move in moves:
                if move.kind == "reposition" and move.card.id == card.id:
                    if (move.zone, move.slot) == (Zone.CHARACTER, slot):
                        self._arranged.add(card.id)
                        return move
        return None

    # Picks

    def _pick(self, state: GameState, moves: list[Move]) -> Move:
        """A treasure, a character or a hero. Heroes are picked at random."""
        picks = [move for move in moves if move.kind == "pick"]
        if not picks:
            return self.rng.choice(moves)
        if all(self._is(m.card, "Character") for m in picks):
            return max(
                picks,
                key=lambda m: self.appeal(m.card, state)
                + self.weights["level"] * self.catalog[m.card.template].level,
            )
        if not all(self._is(m.card, "Treasure") for m in picks):
            return self.rng.choice(picks)

        def level(card: Card | None) -> int:
            known = self.catalog.get(card.template) if card else None
            return known.level if known else 0

        def gain(move: Move) -> float:
            if move.target:
                return self.rate.trade(move.card, move.target, state)
            return self.rate.gain(move.card, state)

        best = max(picks, key=lambda m: (gain(m), -level(m.target)))
        skip = next((move for move in moves if move.kind == "skip"), None)
        if skip and best.target and gain(best) < BETTER:
            return skip  # what we have is as good, and skipping pays gold
        return best

    # Helpers

    def _is(self, card: Card, kind: str) -> bool:
        known = self.catalog.get(card.template)
        return known is not None and known.type == kind

    def _characters(self, cards: dict[int, Card]) -> list[Card]:
        return [card for card in cards.values() if self._is(card, "Character")]

    def _text(self, card: Card) -> str:
        return plain_text(self.catalog[card.template].text)

    def _usual(self, state: GameState) -> float:
        """Strength of a typical card on our board."""
        return self.rate.board(state.board.values()) / BOARD_SIZE + 5


def _count(costs: list[int], gold: int) -> int:
    """How many of these the gold buys, the cheapest first."""
    bought = 0
    for cost in sorted(costs):
        gold -= cost
        if gold < 0:
            break
        bought += 1
    return bought


def _progress(state: GameState) -> float:
    return min(state.round, LAST_ROUND) / LAST_ROUND
