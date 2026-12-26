"""Teach a network to choose what our own player chose in recorded games.

    model = learn(sorted(folder.glob("record_*.txt")), "data/cards.json")
    model.save("brawlin/imitation.npz")

Works offline, from the recordings only. See docs/learning.md.
"""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import catalog, session
from .catalog import CardParams
from .learned import (
    HIDDEN, NOTHING, Batch, Encoder, Model, Network, Option, View, favourite, options,
    softmax,
)  # fmt: skip
from .league import WORKERS
from .moves import BOARD_SLOTS, legal_moves
from .policy import ShopPolicy
from .protocol import NO_GUID, Zone
from .shop_replay import Action, actions, turns
from .state import GameState

DECISIONS = 64  # in one step
EPOCHS = 40  # at most
PATIENCE = 6  # epochs without getting better
RATE = 1e-3
FADE = 0.2  # of the weights, towards zero
DROP = 0.5  # of the network, at random, so that it learns no single game by heart
FOLDS = 5  # one part of the games to stop at the right time, one to test on


@dataclass
class Decision:
    game: int
    round: int
    kind: str
    view: View
    chosen: int  # the row of the option that was taken
    same: tuple[int, ...]  # and of those that come to the same, like a second copy
    rules: bool | None = None  # whether the shop policy takes it too


def names(cards: dict[int, CardParams]) -> list[str]:
    """Every card that can turn up. The first stands for no card."""
    return ["", *sorted({card.name for card in cards.values() if card.name})]


def taken(state: GameState, action: Action) -> tuple | None:
    """The key of the option an action was, or None if it is not one we learn."""
    kind, target = action.kind, None
    if kind in ("end turn", "lock", "roll", "skip"):
        return None if kind == "lock" and state.shop_locked else (kind, None, None)
    if kind in ("buy", "move"):
        card = state.cards.get(action.card)
        if card is None:
            return None
        if kind == "move":
            if (card.zone, action.zone) != (Zone.HAND, Zone.CHARACTER):
                return None  # only a new place
            kind = "play"
        if card.makes_triple:
            return kind, card.id, None  # merges, wherever it is put
        if action.zone == Zone.HAND:
            return "keep", card.id, None
        if len(state.board) == len(BOARD_SLOTS) and action.slot in state.board:
            if kind == "buy":
                return "keep", card.id, None  # and played at once
            target = state.board[action.slot].id
        return kind, card.id, target
    if action.target not in (None, NO_GUID):
        target = action.target
    return kind, action.card, target


def collect(
    recordings: Iterable[Path],
    cards: dict[int, CardParams],
    compare: bool = False,
    missed: Counter | None = None,
) -> Iterator[Decision]:
    """Every recorded decision between at least two options.

    With `compare`, also what the shop policy would do. `missed` counts what was done
    but is no option for us.
    """
    encoder = Encoder(cards, names(cards))
    for game, path in enumerate(recordings):
        messages = [e.message for e in session.load(path).events if e.from_server]
        for turn in turns(messages):
            for state, action in actions(turn):
                key = None if action.kind == "start" else taken(state, action)
                if key is None:
                    continue
                rules = ShopPolicy(cards)
                moves = legal_moves(state, cards)
                found = options(state, moves, rules)
                keys = [option.key for option in found]
                if key not in keys:
                    if missed is not None:
                        missed[key[0]] += 1
                    continue
                if len(found) < 2:
                    continue
                chosen = keys.index(key)
                same = tuple(
                    n for n, option in enumerate(found) if _alike(option, found[chosen])
                )
                agrees = None
                if compare:
                    agrees = _rules_choose(rules, state, moves, found) in same
                view = encoder.view(state, found)
                yield Decision(game, state.round, key[0], view, chosen, same, agrees)


def _alike(one: Option, other: Option) -> bool:
    """Whether two options differ only in which of two equal cards they use."""

    def look(card):
        if card is None:
            return None
        return card.template, card.cost, card.attack, card.health, card.zone

    return (one.kind, look(one.card), look(one.target)) == (
        other.kind, look(other.card), look(other.target),
    )  # fmt: skip


def _rules_choose(rules, state, moves, found: Sequence[Option]) -> int | None:
    """The row of the option the shop policy takes."""
    move = rules.choose(state, [m for m in moves if m.kind != "reposition"])
    kind, target = move.kind, move.target
    if kind in ("buy", "play") and not move.card.makes_triple:
        if move.zone == Zone.HAND:
            kind = "keep"
        elif len(state.board) == len(BOARD_SLOTS):
            target = state.board.get(move.slot)
    ids = move.card and move.card.id, target and target.id
    keys = [option.key for option in found]
    return keys.index((kind, *ids)) if (kind, *ids) in keys else None


# Training


@dataclass(frozen=True)
class Score:
    right: float  # how often its favourite is what our player did
    loss: float  # how surprised it is; lower is better


def judge(network: Network, decisions: Sequence[Decision], vocabulary: int) -> Score:
    right, loss = 0, 0.0
    for start in range(0, len(decisions), 512):
        part = decisions[start : start + 512]
        batch = Batch([d.view for d in part], vocabulary)
        score = network.scores(batch)
        chance = softmax(score, batch)
        ends = [*batch.starts[1:], len(score)]
        for decision, first, end in zip(part, batch.starts, ends, strict=True):
            right += favourite(decision.view, chance[first:end]) in decision.same
            loss -= np.log(sum(chance[first + n] for n in decision.same) + 1e-12)
    return Score(right / len(decisions), float(loss) / len(decisions))


def split(decisions: Sequence[Decision]) -> tuple[list[Decision], ...]:
    """Whole games to train on, to know when to stop, and to test on."""
    parts: tuple[list[Decision], ...] = [], [], []
    for decision in decisions:
        parts[{0: 2, 1: 1}.get(decision.game % FOLDS, 0)].append(decision)
    return parts


def train(
    decisions: Sequence[Decision],
    names: list[str],
    check: Sequence[Decision] = (),
    epochs: int = EPOCHS,
    seed: int = 0,
    tell: Callable[[int, float, Score | None], None] = lambda *_: None,
) -> tuple[Network, int]:
    """Returns the network and the epochs it took. With `check` it stops when that
    does not get better any more, and goes back to its best."""
    rng, view = np.random.default_rng(seed), decisions[0].view
    network = Network.new(len(view.state), view.options.shape[1], len(names), seed)
    speed = {name: np.zeros_like(w) for name, w in network.weights.items()}
    power = {name: np.zeros_like(w) for name, w in network.weights.items()}
    best, best_epoch, kept, step = None, 0, None, 0
    for epoch in range(1, epochs + 1):
        order, losses = rng.permutation(len(decisions)), []
        for start in range(0, len(order), DECISIONS):
            part = [decisions[i] for i in order[start : start + DECISIONS]]
            batch = Batch([d.view for d in part], len(names))
            chosen = batch.starts + [d.chosen for d in part]
            drop = rng.random((len(batch.of), HIDDEN)) >= DROP
            loss, slopes = network.learn(batch, chosen, drop / np.float32(1 - DROP))
            losses.append(loss)
            step += 1
            for name, slope in slopes.items():  # Adam, with weights that fade
                speed[name] += 0.1 * (slope - speed[name])
                power[name] += 0.001 * (slope * slope - power[name])
                move = speed[name] / (1 - 0.9**step)
                move /= np.sqrt(power[name] / (1 - 0.999**step)) + 1e-8
                network.weights[name] -= RATE * (move + FADE * network.weights[name])
        score = judge(network, check, len(names)) if check else None
        tell(epoch, float(np.mean(losses)), score)
        if score and (best is None or score.loss < best):
            best, best_epoch = score.loss, epoch
            kept = {name: w.copy() for name, w in network.weights.items()}
        elif score and epoch - best_epoch >= PATIENCE:
            break
    if kept:
        network.weights = kept
    _fill_unseen(network, decisions)
    return network, best_epoch or epochs


def _fill_unseen(network: Network, decisions: Sequence[Decision]) -> None:
    """Cards that never came up count as an average one, not as noise."""
    seen = {NOTHING}
    for decision in decisions:
        seen.update(decision.view.cards.tolist(), decision.view.targets.tolist())
        seen.update(card for bag in decision.view.bags for card in bag)
    cards = network.weights["cards"]
    known = sorted(seen - {NOTHING})
    unseen = [n for n in range(len(cards)) if n not in seen]
    cards[unseen] = cards[known].mean(axis=0)


def report(decisions: Sequence[Decision], network: Network, size: int) -> Iterator[str]:
    """How often network and rules do what our player did, by kind of decision."""
    kinds = Counter(d.kind for d in decisions)
    for kind, count in [("all", len(decisions)), *kinds.most_common()]:
        part = [d for d in decisions if kind in ("all", d.kind)]
        chance = np.mean([len(d.same) / len(d.view.cards) for d in part])
        line = f"{kind:9} {count:5}  learned {judge(network, part, size).right:4.0%}"
        if all(d.rules is not None for d in part):
            line += f"  rules {np.mean([d.rules for d in part]):4.0%}"
        yield line + f"  by chance {chance:4.0%}"


def learn(
    recordings: Sequence[Path], cards: str | Path, tell: Callable[[str], None] = print
) -> Model:
    """Train, tell how well it does on games it has not seen, then train on all."""
    decisions = collect_all(recordings, cards)
    known = names(catalog.load(cards))
    practice, check, test = split(decisions)
    if not (practice and check and test):
        raise ValueError(f"too few recorded games: {len(recordings)}")
    games = len({d.game for d in decisions})  # some files stop before the first shop
    tell(f"{len(decisions)} decisions from {games} games")
    network, epochs = train(practice, known, check)
    unseen = len({d.game for d in test})
    tell(f"What our player did in {unseen} games left out of the training:")
    for line in report(test, network, len(known)):
        tell(f"  {line}")
    network, _ = train(decisions, known, epochs=epochs)
    about = {"decisions": len(decisions), "games": games, "epochs": epochs}
    return Model(known, network, about)


def collect_all(recordings: Sequence[Path], cards: str | Path) -> list[Decision]:
    """What `collect` finds, with the shop policy compared, on several processors."""
    parts = [(recordings[n::WORKERS], cards) for n in range(WORKERS)]
    found = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for n, part in enumerate(pool.map(_collect_part, parts)):
            for decision in part:
                decision.game = decision.game * WORKERS + n
            found += part
    return sorted(found, key=lambda decision: decision.game)


def _collect_part(part: tuple[Sequence[Path], str | Path]) -> list[Decision]:
    recordings, cards = part
    return list(collect(recordings, catalog.load(cards), compare=True))
