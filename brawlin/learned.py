"""A player that learned its choices instead of following written rules.

    policy = LearnedPolicy(catalog)
    move = policy.choose(state, legal_moves(state, catalog))

Every sensible way to go on (an Option) gets a score from a small neural network, and
the highest wins. brawlin/imitate.py trains it on recorded games: see docs/learning.md.
Needs numpy, which nothing else in the bot does.
"""

import json
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from math import log1p
from pathlib import Path

import numpy as np

from .catalog import KEYWORDS, SUBTYPES, CardParams
from .moves import BOARD_SLOTS, HAND_SLOTS, Move
from .policy import ShopPolicy
from .protocol import Card, Zone
from .state import GameState

MODEL = Path(__file__).with_name("imitation.npz")  # copies our own player
TRAINED = Path(__file__).with_name("trained.npz")  # and got better by playing
KINDS = (
    "end turn", "lock", "roll", "sell", "cast", "buy", "keep", "play", "pick", "skip",
)  # fmt: skip
TRIBES = tuple(name for name in SUBTYPES.values() if name not in ("Neutral", "None"))
BAGS = ("board", "hand", "treasures", "shop", "hero")
EMBEDDING = 12  # numbers that describe a card, all learned
HIDDEN = 96
NOTHING = 0  # the number of "no card"
KEEPS_BEST = 8  # from this round on, the strongest character is not for sale


@dataclass(frozen=True)
class Option:
    """A way to go on. Where exactly a card goes is left to the rules."""

    kind: str  # "keep" is buying into the hand
    move: Move
    card: Card | None = None
    # What a spell is cast on, a treasure replaces or a character pushes off the board.
    target: Card | None = None

    @property
    def key(self) -> tuple:
        return (
            self.kind,
            self.card.id if self.card else None,
            self.target.id if self.target else None,
        )


def options(state: GameState, moves: Sequence[Move], policy: ShopPolicy) -> list[Option]:
    """The legal moves, without those that come to the same or lead nowhere."""
    found: list[Option] = []
    placed: dict[tuple[str, str], dict[tuple[Zone, int], Move]] = {}
    for move in moves:
        if move.kind in ("buy", "play"):
            places = placed.setdefault((move.kind, move.card.id), {})
            places[move.zone, move.slot] = move
        elif move.kind == "lock" and state.shop_locked:
            continue  # going back and forth leads nowhere
        elif move.kind != "reposition":
            found.append(Option(move.kind, move, move.card, move.target))
    board, hand = state.board, state.hand
    room = len(board) < len(BOARD_SLOTS)
    free = next((slot for slot in HAND_SLOTS if slot not in hand), None)
    for (kind, _), places in placed.items():
        card = next(iter(places.values())).card
        if room or card.makes_triple:
            if move := policy._place(card, state, places):
                found.append(Option(kind, move, card))
        elif kind == "play":  # buying over a character is keeping and then playing
            for slot, other in board.items():
                if move := places.get((Zone.CHARACTER, slot)):
                    found.append(Option(kind, move, card, other))
        if kind == "buy" and free is not None and not card.makes_triple:
            if move := places.get((Zone.HAND, free)):
                found.append(Option("keep", move, card))
    return found


# What the network sees


@dataclass
class View:
    """One decision in numbers. Cards are numbers in the list of names."""

    state: np.ndarray
    bags: tuple[tuple[int, ...], ...]  # the cards in each of BAGS
    options: np.ndarray  # a row for each
    cards: np.ndarray
    targets: np.ndarray


class Encoder:
    def __init__(self, catalog: dict[int, CardParams], names: Sequence[str]):
        self.catalog = catalog
        self.number = {name: n for n, name in enumerate(names)}
        # Stands in for the values of the shop policy, without its habits.
        self.rules = ShopPolicy(catalog, weights={})
        self.traits = cache(self._traits)

    def view(self, state: GameState, found: Sequence[Option]) -> View:
        rate, usual = self.rules.rate, self.rules._usual(state)
        board = self.rules._characters(state.board)
        hand = self.rules._characters(state.hand)
        copies = Counter(self._name(card) for card in (*board, *hand) if not card.golden)
        tribes = Counter(t for card in board for t in rate.unit(card).tribes)
        gains = self._gains(state, found, usual)
        rows = [
            self._option(option, gain, state, copies, tribes, usual)
            for option, gain in zip(found, gains, strict=True)
        ]
        shop = self.rules._characters(state.shop)
        buying = [g for o, g in zip(found, gains) if o.kind in ("buy", "keep")]
        player = state.player
        numbers = [
            1.0,
            state.round / 15,
            state.gold / 12,
            state.level / 6,
            (player.experience if player else 0) / 3,
            max(state.health, 0) / 40,
            state.health <= 10,
            len(board) / 7,
            len(board) == 7,
            len(hand) / 4,
            len(hand) == 4,
            len(state.treasures) / 3,
            state.shop_locked,
            state.choice is not None,
            len(shop) / 5,
            sum(card.cost <= state.gold for card in shop) / 5,
            min((card.cost for card in shop), default=0) / 6,
            any(card.makes_triple for card in shop),
            any(card.makes_pair for card in shop),
            any(card.makes_triple and card.cost > state.gold for card in shop),
            max(buying, default=0.0),
            _tame(rate.board(board) / 100),
            sum(card.golden for card in board) / 7,
            sum(count > 1 for count in copies.values()) / 3,
            *(tribes[tribe] / 7 for tribe in TRIBES),
        ]
        hero = [state.hero] if state.hero else []
        groups = (
            board, hand, state.treasures.values(), state.shop.values(), hero,
        )  # fmt: skip
        return View(
            np.array(numbers, np.float32),
            tuple(tuple(self._number(card) for card in group) for group in groups),
            np.array(rows, np.float32),
            np.array([self._number(option.card) for option in found]),
            np.array([self._number(option.target) for option in found]),
        )

    def _name(self, card: Card) -> str:
        return self.catalog[card.template].name

    def _number(self, card: Card | None) -> int:
        known = self.catalog.get(card.template) if card else None
        return self.number.get(known.name, NOTHING) if known else NOTHING

    def _transforms(self, spell: Card) -> bool:
        text = self.rules._text(spell)
        return text.startswith("Transform") or ". Transform" in text

    def _gains(
        self, state: GameState, found: Sequence[Option], usual: float
    ) -> list[float]:
        """Strength each option adds, as far as the evaluator can tell."""
        rate, seen = self.rules.rate, {}

        def gain(option: Option) -> float:
            card, target = option.card, option.target
            kind = self.catalog[card.template].type if card else None
            if kind == "Treasure" and option.kind == "pick":
                if target:
                    return rate.trade(card, target, state)
                return rate.gain(card, state)
            if kind == "Spell" and option.kind == "cast":
                known = rate.spell_gain(card, state, target)
                if known is None and target and self._transforms(card):
                    known = rate.transform_gain(card, state, target)
                return known or 0.0
            if kind != "Character":
                return 0.0
            if option.kind == "sell":
                return -rate.character(rate.unit(card))
            if target:  # a character for a character
                new = rate.character(rate.unit(card))
                return new - rate.character(rate.unit(target))
            return rate.gain(card, state)

        result = []
        for option in found:
            same = option.kind in ("buy", "keep") and not option.target
            key = ("gain", option.card.id) if same else option.key
            if key not in seen:
                seen[key] = _tame(gain(option) / usual)
            result.append(seen[key])
        return result

    def _option(
        self, option: Option, gain: float, state: GameState,
        copies: Counter, tribes: Counter, usual: float,
    ) -> list[float]:  # fmt: skip
        card, target = option.card, option.target
        paid = option.kind in ("buy", "keep", "cast")
        cost = card.cost if card and paid else int(option.kind == "roll")
        row = [
            *(option.kind == kind for kind in KINDS),
            cost / 6,
            (state.gold - cost) / 12,
            paid and cost == state.gold,
            gain,
            *self._seen(card, copies, usual),
            *self._seen(target, copies, usual),
            card is not None and card.makes_pair,
            card is not None and card.makes_triple,
        ]
        if card is None:
            return row + [0.0] * (2 + len(TRIBES) + len(KEYWORDS))
        own = self.rules.rate.unit(card).tribes
        shared = [tribes[t] - (card.zone == Zone.CHARACTER) for t in own]
        known = [tribes[t] for t in own - {"Good", "Evil"}]
        row += [max(shared, default=0) / 7, max(known, default=0) / 7]
        return row + self.traits(card.template)

    def _seen(self, card: Card | None, copies: Counter, usual: float) -> list[float]:
        """What matters of a card, whatever is done with it."""
        if card is None:
            return [0.0] * 9
        known = self.catalog[card.template]
        points = max(card.attack, 0) + max(card.health, 0)
        return [
            known.level / 6,
            log1p(max(card.attack, 0)) / 4,
            log1p(max(card.health, 0)) / 4,
            _tame(points / usual),
            _tame((points - known.attack - known.health) / usual),
            card.golden,
            copies[known.name] / 2,
            card.zone == Zone.CHARACTER,
            card.counter / 5,
        ]

    def _traits(self, template: int) -> list[float]:
        known = self.catalog[template]
        return [
            *(float(tribe in known.subtypes) for tribe in TRIBES),
            *(float(word in known.keywords) for word in KEYWORDS),
        ]


def _tame(value: float) -> float:
    """Keeps huge numbers from drowning out the rest."""
    return log1p(value) if value >= 0 else -log1p(-value)


# The network


class Batch:
    """Several decisions one after another, as one table of options."""

    def __init__(self, views: Sequence[View], vocabulary: int):
        sizes = np.array([len(view.cards) for view in views])
        self.state = np.stack([view.state for view in views])
        self.options = np.concatenate([view.options for view in views])
        self.cards = np.concatenate([view.cards for view in views])
        self.targets = np.concatenate([view.targets for view in views])
        self.of = np.repeat(np.arange(len(views)), sizes)  # the decision of each row
        self.starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        # How often each card is in each bag.
        self.bags = np.zeros((len(BAGS), len(views), vocabulary), np.float32)
        for i, view in enumerate(views):
            for b, bag in enumerate(view.bags):
                for card in bag:
                    self.bags[b, i, card] += 1


class Network:
    """Scores for options: two layers on what it sees and on learned card numbers."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.weights = weights

    @classmethod
    def new(cls, state: int, option: int, vocabulary: int, seed: int = 0) -> "Network":
        rng = np.random.default_rng(seed)
        wide_state = state + len(BAGS) * EMBEDDING
        wide_option = option + 3 * EMBEDDING

        def table(rows: int, columns: int, size: float) -> np.ndarray:
            return rng.normal(0, size, (rows, columns)).astype(np.float32)

        cards = table(vocabulary, EMBEDDING, 0.1)
        cards[NOTHING] = 0
        return cls({
            "cards": cards,
            "state": table(wide_state, HIDDEN, wide_state**-0.5),
            "option": table(wide_option, HIDDEN, wide_option**-0.5),
            "second": table(HIDDEN, HIDDEN // 2, HIDDEN**-0.5),
            "second bias": np.zeros(HIDDEN // 2, np.float32),
            "score": table(HIDDEN // 2, 1, 0.01),
            "direct": np.zeros((option, 1), np.float32),
        })  # fmt: skip

    def scores(self, batch: Batch) -> np.ndarray:
        return self._forward(batch)[0]

    def _forward(self, batch: Batch, drop: np.ndarray | None = None):
        w, cards = self.weights, self.weights["cards"]
        bags = batch.bags @ cards  # bag, decision, embedding
        of_state = np.concatenate([batch.state, *bags], axis=1)
        card, target, board = cards[batch.cards], cards[batch.targets], bags[0][batch.of]
        of_option = np.concatenate([batch.options, card, target, card * board], axis=1)
        first = (of_state @ w["state"])[batch.of] + of_option @ w["option"]
        on = first > 0
        first = first * on if drop is None else first * on * drop
        second = first @ w["second"] + w["second bias"]
        second_on = second > 0
        second = second * second_on
        score = (second @ w["score"] + batch.options @ w["direct"])[:, 0]
        return score, (of_state, card, board, of_option, on, first, second_on, second)

    def learn(
        self, batch: Batch, chosen: np.ndarray, drop: np.ndarray | None = None
    ) -> tuple[float, dict[str, np.ndarray]]:
        """The loss (how surprising the chosen rows were) and its slopes."""
        score, kept = self._forward(batch, drop)
        chance = softmax(score, batch)
        count = len(batch.starts)
        loss = float(-np.log(chance[chosen] + 1e-12).mean())
        wrong = chance.copy()
        wrong[chosen] -= 1
        return loss, self._slopes(batch, wrong / count, kept, drop)

    def _slopes(
        self, batch: Batch, wrong: np.ndarray, kept: tuple,
        drop: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:  # fmt: skip
        """From how the loss changes with each score to how it does with each weight."""
        w = self.weights
        of_state, card, board, of_option, on, first, second_on, second = kept
        wrong = wrong[:, None].astype(np.float32)
        slopes = {
            "score": second.T @ wrong,
            "direct": batch.options.T @ wrong,
        }
        back = (wrong @ w["score"].T) * second_on
        slopes["second"] = first.T @ back
        slopes["second bias"] = back.sum(axis=0)
        back = (back @ w["second"].T) * on
        if drop is not None:
            back = back * drop
        slopes["option"] = of_option.T @ back
        by_state = np.add.reduceat(back, batch.starts, axis=0)
        slopes["state"] = of_state.T @ by_state

        to_state = np.split(by_state @ w["state"].T, _cuts(batch.state, len(BAGS)), 1)[1:]
        to_card, to_target, to_both = np.split(
            back @ w["option"].T, _cuts(batch.options, 3), 1
        )[1:]
        to_state[0] = to_state[0] + np.add.reduceat(to_both * card, batch.starts, axis=0)
        cards = sum(bag.T @ to for bag, to in zip(batch.bags, to_state, strict=True))
        np.add.at(cards, batch.cards, to_card + to_both * board)
        np.add.at(cards, batch.targets, to_target)
        cards[NOTHING] = 0
        slopes["cards"] = cards
        return slopes


def _cuts(plain: np.ndarray, embeddings: int) -> list[int]:
    return [plain.shape[1] + EMBEDDING * n for n in range(embeddings)]


def softmax(score: np.ndarray, batch: Batch) -> np.ndarray:
    """Scores as chances, for each decision on its own."""
    top = np.maximum.reduceat(score, batch.starts)[batch.of]
    raised = np.exp(score - top)
    return raised / np.add.reduceat(raised, batch.starts)[batch.of]


def favourite(view: View, chances: np.ndarray) -> int:
    """The row to choose: the likeliest of the likeliest kind.

    Selling can be likely while no single sale is, as there are many to choose from.
    """
    kinds = view.options[:, : len(KINDS)]  # a one in the column of its kind
    kind = (kinds.T @ chances).argmax()
    return int((chances * kinds[:, kind]).argmax())


@dataclass
class Model:
    names: list[str]  # of cards, in the order of their numbers
    network: Network
    about: dict

    def save(self, path: str | Path) -> None:
        about = json.dumps({"names": self.names, "about": self.about})
        weights = {k: v.astype(np.float32) for k, v in self.network.weights.items()}
        np.savez_compressed(path, about=np.array(about), **weights)

    @classmethod
    def load(cls, path: str | Path = MODEL) -> "Model":
        with np.load(path, allow_pickle=False) as file:
            about = json.loads(str(file["about"]))
            weights = {name: file[name] for name in file.files if name != "about"}
        return cls(about["names"], Network(weights), about["about"])


# Playing


class LearnedPolicy(ShopPolicy):
    """Chooses with the network. Only where cards stand still follows the rules."""

    def __init__(
        self,
        catalog: dict[int, CardParams],
        rng: random.Random | None = None,
        model: Model | None = None,
    ):
        super().__init__(catalog, rng)
        self.model = model or shipped()
        self.encoder = Encoder(catalog, self.model.names)
        self._ending = False  # the turn: only places are left to change

    def choose(self, state: GameState, moves: list[Move]) -> Move:
        if state.round != self._round:
            self._new_round(state)
            self._ending = False
        if (self._ending or self._short(state)) and not state.choice:
            self._ending = True
            return self._end(state, moves)
        found = [
            option
            for option in options(state, moves, self)
            # Two cards could take each other's place forever.
            if not (option.kind == "play" and option.card.id in self._played)
            and not self._wasteful(option, state)
        ]
        if not found:
            return self.rng.choice(moves)
        view = self.encoder.view(state, found)
        batch = Batch([view], len(self.model.names))
        chances = softmax(self.model.network.scores(batch), batch)
        best = found[self._decide(state, found, view, chances)]
        if best.kind == "end turn":
            self._ending = True
            return self._end(state, moves)
        if best.kind == "play":
            self._played[best.card.id] = set()
        return best.move

    def _wasteful(self, option: Option, state: GameState) -> bool:
        """Mistakes that it still makes in live games, mostly late, where league games
        gave it little practice: selling its strongest character, or transforming one
        into something that is probably worse."""
        rate = self.encoder.rules.rate
        if option.kind == "sell":
            board = self._characters(state.board)
            if state.round < KEEPS_BEST or option.card not in board:
                return False
            best = max(board, key=lambda card: rate.character(rate.unit(card)))
            return len(board) > 1 and option.card == best
        if option.kind != "cast" or not option.target:
            return False
        if not self.encoder._transforms(option.card):
            return False
        gain = rate.transform_gain(option.card, state, option.target)
        return gain is not None and gain <= 0

    def _end(self, state: GameState, moves: list[Move]) -> Move:
        """Everyone to their place, and then the fight."""
        ending = next(move for move in moves if move.kind == "end turn")
        return self._arrange(state, moves) or ending

    def _decide(
        self, state: GameState, found: list[Option], view: View, chances: np.ndarray
    ) -> int:
        return self._row(view, chances)

    def _row(self, view: View, chances: np.ndarray) -> int:
        return favourite(view, chances)


@cache
def shipped(path: Path = MODEL) -> Model:
    return Model.load(path)
