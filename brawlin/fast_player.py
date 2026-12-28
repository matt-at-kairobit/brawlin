"""The learned player in the compiled engine: the same choices as learned.py, much faster.

    mind = Mind(engine, shipped(TRAINED))    # for any number of players and threads
    turn = Turn(mind)                        # one for each player
    game.apply(seat, turn.choose(game.shop(seat)))
    mind.finish(game)                        # or let it play for everyone, to the end

What card texts mean is worked out here, by the functions of evaluate.py, and handed over
as numbers. Needs numpy. See docs/fast-engine.md.
"""

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import evaluate
from .catalog import KEYWORDS, CardParams
from .evaluate import BRAWL_ONLY, Evaluator, Unit, plain_text, tribes_needed
from .fast import MASK, NO_ROOM, PROBLEMS, TRIBES, Engine, tribes
from .fast_game import FastGame
from .fast_shop import FastShop, checked, read
from .learned import BAGS, KINDS, NOTHING, Model, View
from .learned import TRIBES as SHOWN_TRIBES
from .moves import BOARD_SLOTS
from .positions import DOUBLE_SLAY, FRAGILE, OTHER_SUPPORT

STATE = 24 + len(SHOWN_TRIBES)
OPTION = len(KINDS) + 26 + len(SHOWN_TRIBES) + len(KEYWORDS)
ROOM = 1 << 15
TABLES = "cards", "state", "option", "second", "second bias", "score", "direct"


@dataclass(frozen=True)
class Thought:
    """What a decision is made from."""

    view: View
    scores: np.ndarray
    chances: np.ndarray


class Mind:
    def __init__(self, engine: Engine, model: Model):
        self.engine, self._library = engine, engine.library
        w = model.network.weights
        vocabulary, embedding = w["cards"].shape
        self.vocabulary = vocabulary
        first, second = w["second"].shape
        inputs = w["state"].shape[0], w["option"].shape[0]
        if inputs != (STATE + len(BAGS) * embedding, OPTION + 3 * embedding):
            raise ValueError("the engine shows a network other things than this one knows")
        row = np.concatenate([w[name].ravel() for name in TABLES]).astype(np.float32)
        text = meanings(engine, model.names).encode()
        self.pointer = self._library.mind_new(
            engine.cards, text, len(text),
            row.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(row),
            vocabulary, embedding, first, second,
        )  # fmt: skip
        if not self.pointer:
            raise RuntimeError(PROBLEMS[-1])

    def __del__(self):
        if getattr(self, "pointer", None):
            self._library.mind_free(self.pointer)

    def finish(self, game: FastGame) -> int:
        """Plays for everyone to the end. Returns the number of moves."""
        return checked(self._library.mind_finish(self.pointer, game.pointer))

    def play_round(self, game: FastGame, loose: int = 0, seed: int = 0) -> int:
        """Plays for everyone until the next round. `loose` decisions of a thousand are
        left to chance, by how likely it finds each option. Returns the number of moves."""
        return checked(
            self._library.mind_round(self.pointer, game.pointer, loose, seed & MASK)
        )


SLOTS = len(BOARD_SLOTS)


class Turn:
    """One player, with what it remembers during a round."""

    def __init__(self, mind: Mind):
        self.mind, self._library = mind, mind.engine.library
        self.pointer = self._library.turn_new()

    def __del__(self):
        if getattr(self, "pointer", None):
            self._library.turn_free(self.pointer)

    def choose(self, shop: FastShop) -> int:
        """A move by its number in shop.moves()."""
        return checked(
            self._library.mind_choose(self.mind.pointer, self.pointer, shop.pointer)
        )

    def take(self, shop: FastShop, option: int) -> int:
        """The move for an option of `think`, by its row, whoever chose it."""
        return checked(
            self._library.mind_take(self.mind.pointer, self.pointer, shop.pointer, option)
        )

    def ending(self, shop: FastShop) -> bool:
        """It has decided to end the turn: `choose` puts everyone in their place."""
        return bool(self._library.turn_is_ending(self.pointer, shop.pointer))

    def place(self, shop: FastShop, layout: np.ndarray) -> None:
        """Where `choose` puts everyone at the end of the turn, instead of where the rules
        say: an arrangement as in placing.py."""
        layout = np.array(layout, np.int64)
        if layout.shape != (SLOTS,):
            raise ValueError("an arrangement has a number for each slot")
        row = layout.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        checked(self._library.turn_place(self.pointer, shop.pointer, row))

    def options(self, shop: FastShop) -> list[tuple[int, int, int]]:
        """What each option of `think` is about: its kind (of KINDS in learned.py), and
        its card and target by their place on the table, or -1. The card of a pick is
        the number of what is offered."""
        found = read(
            lambda pointer, out, room: self._library.mind_options(
                self.mind.pointer, self.pointer, pointer, out, room
            ),
            shop.pointer,
        )
        return list(zip(found[::3], found[1::3], found[2::3], strict=True))

    def think(self, shop: FastShop) -> Thought:
        """What it would choose from, without the end of the turn."""
        room = ROOM
        while True:
            out = np.empty(room, np.float32)
            size = self._library.mind_think(
                self.mind.pointer, self.pointer, shop.pointer,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), room,
            )  # fmt: skip
            if size != NO_ROOM:
                break
            room *= 2
        found, at = out[: checked(size)], 1 + STATE
        count, state, bags = int(found[0]), found[1:at], []
        for _ in BAGS:
            end = at + 1 + int(found[at])
            bags.append(tuple(map(int, found[at + 1 : end])))
            at = end
        rows = found[at:].reshape(count, OPTION + 4)
        cards, targets = rows[:, OPTION : OPTION + 2].astype(int).T
        view = View(state, tuple(bags), rows[:, :OPTION], cards, targets)
        return Thought(view, rows[:, OPTION + 2], rows[:, OPTION + 3])


def meanings(engine: Engine, names: Sequence[str]) -> str:
    """What the cards' texts mean, for `meaning` in state.rs: a line for every card."""
    rate, numbers = Evaluator({}), {name: n for n, name in enumerate(names)}
    lines = []
    for card in engine.catalog.values():
        fields = [*_ability(rate, card), *_blessing(card), *_change(card), *_own(card)]
        fields += [*_other_support(card), card.name == DOUBLE_SLAY, card.name in FRAGILE]
        fields.append(numbers.get(card.name, NOTHING))
        lines.append("\t".join(repr(float(field)) for field in fields))
    return "\n".join(lines)


def _whom(tribe: str | None) -> int:
    return -1 if tribe is None else TRIBES.get(tribe, 0)


def _ability(rate: Evaluator, card: CardParams) -> tuple[float, float, int]:
    """Points with and without the tribes it needs, and those tribes."""
    unit = Unit(card, card.attack, card.health, frozenset(card.subtypes))
    company = Unit(card, 0, 0, frozenset(TRIBES))
    points = rate._ability(unit, [company]), rate._ability(unit, [])
    return *points, tribes(tribes_needed(card.text))


def _blessing(card: CardParams) -> tuple[int, ...]:
    text = plain_text(card.text)
    if found := evaluate._GIVE_ALL.search(text):
        kind, whom, bonus, lasts = 1, -1, found.group(1, 2, 3), found[4]
    elif found := evaluate._GIVE_ONE.search(text):
        whom = _whom(evaluate._tribe(found[1]))
        kind, bonus, lasts = 2, found.group(2, 3, 4), found[5]
    else:
        return (0,) * 5
    percent = 100 if lasts == "permanently" else round(100 * BRAWL_ONLY)
    return kind, whom, *evaluate._bonus(*bonus), percent


def _change(card: CardParams) -> tuple[int, ...]:
    text = plain_text(card.text)
    says = text.startswith("Transform") or ". Transform" in text
    if not (found := evaluate._TRANSFORM.search(text)):
        return says, 0, 0, 0, 0, 0
    extra = evaluate._bonus(*found.group(3, 4, 5)) if found[3] else (0, 0)
    wanted = TRIBES[found[1]] if found[1] else 0
    return says, 1, found[2] == "one level higher", wanted, *extra


def _own(card: CardParams) -> tuple[int, int, int]:
    """What Evaluator._own_bonus makes of the text."""
    text = plain_text(card.text)
    if text.startswith("I have ") and " your " in text:
        return 1, 0, 0
    if not (found := evaluate._OWN_BONUS.match(text)):
        return 0, 0, 0
    if found[3].startswith("if you have 20 or less health"):
        return 2, int(found[1]), int(found[2])
    if found[3].startswith("for each Treasure"):
        return 3, int(found[1]), int(found[2])
    return 1, 0, 0


def _other_support(card: CardParams) -> tuple[int, int]:
    """Whom a Support without a plain bonus helps, and the points for that."""
    word = plain_text(card.text).partition("Support:")[0].split()
    whom = evaluate._tribe(word[-1]) if word else None
    return _whom(whom), OTHER_SUPPORT.get(card.name, 1)
