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
from pathlib import Path

from .catalog import CardParams
from .evaluate import BOARD_SIZE, Evaluator, plain_text, tribes_needed
from .moves import HAND_SLOTS, Move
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
GAPS = 2  # with this many empty slots, characters come before anything else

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
CONSUMES = ("Devour", "Swallow")


class ShopPolicy:
    def __init__(self, catalog: dict[int, CardParams], rng: random.Random | None = None):
        self.catalog = catalog
        self.rate = Evaluator(catalog)
        self.rng = rng or random.Random()
        self._round = 0
        self._played: set[str] = set()  # moved from the hand this round

    def choose(self, state: GameState, moves: list[Move]) -> Move:
        """The best of these legal moves."""
        if state.choice:
            return self._pick(state, moves)
        if state.round != self._round:
            self._round, self._played = state.round, set()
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
            return buys + [(value, m) for value, m in casts if m.card.cost == 0]
        if self._behind(state) and (upgrades := self._upgrades(state, found, casts)):
            return upgrades
        options = buys + casts
        for move in moves:
            if move.kind == "roll":
                value = WEIGHTS["roll"] + WEIGHTS["roll round"] * _progress(state)
                if any(
                    c.cost > state.gold and (c.makes_pair or c.makes_triple)
                    for c in self._characters(state.shop)
                ):
                    value += WEIGHTS["roll wanted"]
                options.append((value, move))
        return options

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
        if not found:
            return []
        found += [(v, m) for v, m, gain in buys if gain < enough and m.card.makes_triple]
        return found + [(v, m) for v, m in casts if not m.card.cost]

    # Buying and selling

    def _buys(self, state: GameState, moves: list[Move]):
        """Each purchase: its value, the move and the strength it adds."""
        usual = self._usual(state)
        full = len(state.board) >= BOARD_SIZE and len(state.hand) >= len(HAND_SLOTS)
        for card in self._characters(state.shop):
            value = self._price(card, state) + self.appeal(card, state)
            gain = self.rate.gain(card, state)
            value += WEIGHTS["strength"] * gain / usual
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
                yield value + WEIGHTS["must sell"], sale, gain

    def _price(self, card: Card, state: GameState) -> float:
        """What a character's level and cost say about it."""
        level = self.catalog[card.template].level
        value = WEIGHTS["level"] * level + WEIGHTS["cost"] * card.cost
        return value + WEIGHTS["level early"] * level * (state.level < TIERS_END)

    def appeal(self, card: Card, state: GameState) -> float:
        """What makes a character better or worse than others of its level."""
        params = self.catalog[card.template]
        value = HABITS["characters"].get(params.name, 0.0)
        if state.level < TIERS_END:
            # Later our player buys Golden Chickens only to sell them again.
            value = HABITS["characters below level 4"].get(params.name, value)
            value += WEIGHTS["tier"] * TIERS.get(params.name, 0)
        value += WEIGHTS["pair"] * card.makes_pair
        value += WEIGHTS["triple"] * card.makes_triple
        # Good and Evil are on nearly every card, so sharing them says little.
        others = [self.rate.unit(c).tribes for c in self._characters(state.board)]
        tribes = self.rate.unit(card).tribes - {"Good", "Evil"}
        shared = max((sum(t in o for o in others) for t in tribes), default=0)
        value += WEIGHTS["tribe"] * shared
        if "Quest:" in plain_text(params.text):
            needed = tribes_needed(params.text)
            if not needed or any(needed & tribes for tribes in others):
                value += WEIGHTS["quest"] * max(0, 1 - state.round / QUEST_ENDS)
        return value

    def _place(self, card: Card, state: GameState, places: dict) -> Move | None:
        """Into a free slot, on the board if there is one."""
        front, back = range(4), BACK_ROW
        supports = "Support" in self.catalog[card.template].keywords
        for slot in (*back, *front) if supports else (*front, *back):
            if slot not in state.board and (Zone.CHARACTER, slot) in places:
                return places[Zone.CHARACTER, slot]
        for slot in HAND_SLOTS:
            if slot not in state.hand and (Zone.HAND, slot) in places:
                return places[Zone.HAND, slot]
        return next(iter(places.values()), None)  # completes a triple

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
                value += WEIGHTS["cost"] * (int(found[1]) - SALE)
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
            if not (move := self._aim(state, casts)):
                continue
            if text.startswith(CONSUMES) and move.target and (
                move.target.zone == Zone.CHARACTER
            ):  # fmt: skip
                continue  # nothing to spare
            value = WEIGHTS["cast"] + WEIGHTS["cast round"] * _progress(state)
            value += HABITS["spells"].get(self.catalog[card.template].name, 0.0)
            value += WEIGHTS["cast loved"] * loved
            value += WEIGHTS["cast xp"] * ("XP" in text)
            value += WEIGHTS["cast free"] * (card.cost == 0 and "another spell" in text)
            yield value, move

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
        for card in self._characters(state.hand):
            if card.id in self._played:
                continue  # stats change with the position: do not swap forever
            places = {
                (m.zone, m.slot): m
                for m in moves
                if m.kind == "play" and m.card.id == card.id
            }
            if len(state.board) < BOARD_SIZE:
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
            self._played.add(best.card.id)
        return best

    # The end of the turn

    def _saving_for_triple(self, state: GameState) -> bool:
        return any(card.makes_triple for card in self._characters(state.shop))

    def _finish(self, state: GameState, moves: list[Move]) -> Move:
        """Lock the shop if it has something for next round, then end the turn."""
        by_kind = {move.kind: move for move in moves}
        if not state.shop_locked and "lock" in by_kind:
            enough = LOCK_EARLY if state.round <= EARLY else LOCK
            for card in self._characters(state.shop):
                if self.appeal(card, state) >= enough:
                    return by_kind["lock"]
        return by_kind.get("end turn") or self.rng.choice(moves)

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
                + WEIGHTS["level"] * self.catalog[m.card.template].level,
            )
        if not all(self._is(m.card, "Treasure") for m in picks):
            return self.rng.choice(picks)

        def level(card: Card | None) -> int:
            known = self.catalog.get(card.template) if card else None
            return known.level if known else 0

        best = max(picks, key=lambda m: (self.rate.gain(m.card, state), -level(m.target)))
        skip = next((move for move in moves if move.kind == "skip"), None)
        if skip and best.target and level(best.target) > level(best.card):
            return skip  # what we have is better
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


def _progress(state: GameState) -> float:
    return min(state.round, LAST_ROUND) / LAST_ROUND
