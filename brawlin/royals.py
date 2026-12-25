"""Forcing one build: upgraded Royals that King Arthur makes grow.

    policy = RoyalsPolicy(catalog)
    move = policy.choose(state, legal_moves(state, catalog))

This aims to be strongest around rounds 10 to 14, and has to live that long. So it
plays like ShopPolicy, only leaning towards Royals, until it owns a reason to go for
them: King Arthur, Sky Castle or two upgraded Royals. From round 9 it needs none.
See docs/royals.md.

- King Arthur gives every upgraded Royal +2/+2 for good at the start of each fight.
- Court Wizard makes an extra ranged attack whenever a Royal of ours is attacked
  and killed, so attack is worth more on it than on anyone else.
"""

from collections.abc import Callable, Iterable
from dataclasses import replace

from .catalog import CardParams
from .evaluate import Evaluator, Unit
from .moves import Move
from .policy import ShopPolicy
from .protocol import Card
from .state import GameState

ARTHUR, WIZARD, CASTLE = "King Arthur", "Court Wizard", "Sky Castle"

DEADLINE = 9  # the round from which we go for the build without a reason
ENOUGH = 2  # upgraded Royals that are a reason to go for the build
PEAK = 14  # the round we want to be strongest in
FORCE = 1.6  # how much more a Royal or Wizard counts than others with the same stats
PATIENCE = 0.5  # how much a bonus that is still to come counts
GROWTH = 2  # attack and health from Arthur; twice that when he is upgraded
EXTRA_ATTACKS = 0.7  # for each Royal, points for a Wizard's attack: see the docs
FRONT = 4

# Points a board gains for good in each fight with this card on it, measured in our
# player's recordings. King Arthur is counted from the Royals he would raise instead.
GROWS = {
    "Riverwish Mermaid": 11.0,
    "Lancelot": 9.5,
    "Darkwood Creeper": 5.2,
    "Ivory Owl": 28.0,  # two points for each of seven characters, twice
}

# How much of that counts. With all of it, the bot buys these far more than our player.
GROWTH_SHARE = 0.3

# Treasures that raise the back row's attack, which is where Wizards stand.
BACK_ROW_ATTACK = {"Sword of Fire and Ice": 6, "Tell Tale Quiver": 3}

# Added to what the shop policy would pay, before going for the build...
LEAN = 0.5  # for a Royal: it decides between cards that are about as good
FIND = 2.0  # for King Arthur, who is a reason to go for it
# ...and after.
ROYAL = 3.0  # in round 0, falling to nothing at our peak: small ones need time to grow
STRENGTH = 0.7  # for a card as strong as a typical one on our board
ROLL = 0.5
ROYAL_PAIR = 1.0
ROYAL_TRIPLE = 2.0
WANTED = {
    ARTHUR: 5.0,
    WIZARD: 4.0,
    "Fairy Godmother": 1.0,  # +2/+2 for Good characters, and nearly all Royals are
}
KEEP = {ARTHUR: 20.0, WIZARD: 3.0}
KEEP_ROYAL = 0.5
KEEP_UPGRADED = 5.0
LOW_HEALTH = 15


def is_royal(unit: Unit) -> bool:
    return "Royal" in unit.tribes


class RoyalsEvaluator(Evaluator):
    """Strength now, with what the Royals still give each other up to our peak."""

    ahead = 1.0  # fights that Arthur's bonus still counts for
    going = False  # whether we go for the build

    def _ability(self, unit: Unit, others: Iterable[Unit]) -> float:
        others = list(others)
        if unit.params.name == ARTHUR:
            growing = [u for u in (unit, *others) if is_royal(u) and u.params.golden]
            each = GROWTH * (2 if unit.params.golden else 1)
            # Someone will be upgraded soon if nobody is yet.
            return self.ahead * 2 * each * max(len(growing), 1)
        if grows := GROWS.get(unit.params.name):
            copies = 2 if unit.params.golden else 1
            return max(super()._ability(unit, others), self._grown(grows) * copies)
        if unit.params.name == WIZARD:
            royals = min(sum(map(is_royal, others)), FRONT)
            extra = EXTRA_ATTACKS * royals * unit.attack
            return super()._ability(unit, others) + extra
        return super()._ability(unit, others)

    def character(self, unit: Unit, others: Iterable[Unit] = ()) -> float:
        points = super().character(unit, others)
        wanted = is_royal(unit) or unit.params.name == WIZARD
        return points * FORCE if wanted and self.going else points

    def _grown(self, points: float) -> float:
        """What a card that adds these points in every fight is worth now."""
        return GROWTH_SHARE * self.ahead * points

    def _level_points(
        self, treasure: CardParams, units: list[Unit], strength: float
    ) -> float:
        points = super()._level_points(treasure, units, strength)
        return points + self._grown(GROWS.get(treasure.name, 0.0))

    def _treasured(
        self, units: list[Unit], treasure: CardParams, sign: int = 1
    ) -> list[Unit]:
        more = sign * BACK_ROW_ATTACK.get(treasure.name, 0)
        return [
            replace(unit, attack=max(unit.attack + more, 0))
            if unit.params.name == WIZARD
            else unit
            for unit in super()._treasured(units, treasure, sign)
        ]


class RoyalsPolicy(ShopPolicy):
    evaluator = RoyalsEvaluator

    def choose(self, state: GameState, moves: list[Move]) -> Move:
        self.rate.ahead = max(1.0, PATIENCE * (PEAK - state.round))
        self.rate.going = self._going(state)
        return super().choose(state, moves)

    def _going(self, state: GameState) -> bool:
        """Whether we own a reason to go for the build, or cannot wait for one."""
        if state.round >= DEADLINE:
            return True
        cards = [*self._characters(state.board), *self._characters(state.hand)]
        upgraded = sum(card.golden and self._royal(card) for card in cards)
        names = {self._name(card) for card in (*cards, *state.treasures.values())}
        return upgraded >= ENOUGH or not names.isdisjoint({ARTHUR, CASTLE})

    def _royal(self, card: Card) -> bool:
        return is_royal(self.rate.unit(card))

    def _name(self, card: Card) -> str:
        return self.catalog[card.template].name

    def _behind(self, state: GameState) -> bool:
        """Once we go for the build, only when the next losses would end the game."""
        return state.health <= LOW_HEALTH if self.rate.going else super()._behind(state)

    def values(self, state: GameState, moves: list[Move]) -> list[tuple[float, Move]]:
        extra = ROLL * self.rate.going
        return [
            (value + extra * (move.kind == "roll"), move)
            for value, move in super().values(state, moves)
        ]

    def _buys(self, state: GameState, moves: list[Move]):
        extra = STRENGTH * self.rate.going / self._usual(state)
        for value, move, gain in super()._buys(state, moves):
            yield value + extra * gain, move, gain

    def appeal(self, card: Card, state: GameState) -> float:
        value = super().appeal(card, state)
        if not self.rate.going:
            return value + LEAN * self._royal(card) + FIND * (self._name(card) == ARTHUR)
        value += WANTED.get(self._name(card), 0.0)
        if self._royal(card):
            value += ROYAL * max(0.0, 1 - state.round / PEAK)
            value += ROYAL_PAIR * card.makes_pair
            value += ROYAL_TRIPLE * card.makes_triple
        return value

    def _worth(self, state: GameState) -> Callable[[Card], float]:
        usual = super()._worth(state)

        def worth(card: Card) -> float:
            value = usual(card) + KEEP.get(self._name(card), 0.0)
            if self._royal(card):
                value += KEEP_ROYAL + KEEP_UPGRADED * card.golden
            return value

        return worth

    def _aim_transform(self, state: GameState, casts: list[Move]) -> Move | None:
        """Not a Royal: it would probably stop being one."""
        others = [m for m in casts if not self._royal(m.target)]
        return super()._aim_transform(state, others) if others else None

    def _pick(self, state: GameState, moves: list[Move]) -> Move:
        """Sky Castle before any other treasure, and never given up again."""
        kept = [m for m in moves if not m.target or self._name(m.target) != CASTLE]
        castles = [m for m in kept if m.card and self._name(m.card) == CASTLE]
        return super()._pick(state, castles or kept)
