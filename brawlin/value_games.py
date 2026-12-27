"""Games to learn the value of a position from: what everyone had at the start of each
round, and the place they finished in.

    prepare("data/cards.json")                       # once in each process
    found, failed = play([1, 2, 3], loose=100)        # Positions of three games

The trained player plays for everyone in the compiled engine. A few of its decisions are
left to chance, as a search also asks about positions that it would avoid. This module
does without torch, so that the processes that play start quickly. See docs/value.md.
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from . import catalog
from .ahead import judge
from .fast import Engine
from .fast_game import FastGame
from .fast_player import Mind, Turn
from .learned import TRAINED, Batch, shipped
from .tokens import Tokens, tokens
from .train import reward

# Decisions of a thousand that are left to chance. In three of four, chance agrees with
# the player, so this makes three or four unusual moves in a game.
LOOSE = 100
ROUND = 0  # its column in Tokens.player


@dataclass(frozen=True)
class Positions:
    """Many positions; `things` has those of all, one position after the other."""

    player: np.ndarray
    things: np.ndarray
    counts: np.ndarray  # of the things of each
    places: np.ndarray  # from 1; 0 if not known
    games: np.ndarray  # the seeds
    critic: np.ndarray  # what the old critic expects, or nan if it was not asked

    def __len__(self) -> int:
        return len(self.counts)

    @property
    def rounds(self) -> np.ndarray:
        return self.player[:, ROUND]

    @property
    def rewards(self) -> np.ndarray:
        return np.array([0.0, *map(reward, range(1, 9))])[self.places]

    def take(self, chosen: np.ndarray) -> "Positions":
        """Some of them, in this order."""
        counts = self.counts[chosen]
        starts = (np.cumsum(self.counts) - self.counts)[chosen]
        # The rows of each: from its start, as many as it has.
        within = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        return Positions(
            self.player[chosen], self.things[np.repeat(starts, counts) + within], counts,
            self.places[chosen], self.games[chosen], self.critic[chosen],
        )  # fmt: skip

    @classmethod
    def of(cls, seen: Sequence[Tokens]) -> "Positions":
        """Without knowing how they ended."""
        counts, none = np.array([len(t.things) for t in seen]), np.zeros(len(seen), int)
        return cls(
            np.stack([t.player for t in seen]), np.concatenate([t.things for t in seen]),
            counts, none, none, np.full(len(seen), np.nan),
        )  # fmt: skip

    @classmethod
    def joined(cls, parts: Sequence["Positions"]) -> "Positions":
        return cls(*(
            np.concatenate([getattr(part, field.name) for part in parts])
            for field in fields(cls)
        ))  # fmt: skip


_mind = None  # in each process


def prepare(cards: str | Path) -> None:
    global _mind
    _mind = Mind(Engine(catalog.load(cards)), shipped(TRAINED))


def play(
    seeds: Sequence[int], loose: int = LOOSE, keep: float = 1.0, critic: bool = False
) -> tuple[Positions | None, int]:
    """A game for each seed, and how many the engine could not finish. `keep` is the
    share of the positions to return, by chance."""
    found, failed = [], 0
    for seed in seeds:
        try:
            found.append(_play(seed, loose, keep, critic))
        except RuntimeError:  # of the engine, about a rule it does not manage
            failed += 1
    found = [positions for positions in found if positions]
    return (Positions.joined(found) if found else None), failed


def _play(seed: int, loose: int, keep: float, critic: bool) -> Positions | None:
    engine, game = _mind.engine, FastGame(_mind.engine, seed)
    rng = np.random.default_rng(seed)
    seen, seats, views = [], [], []
    while not (table := game.table()).over:
        for n, seat in enumerate(table.seats):
            if seat.out or rng.random() >= keep:
                continue
            shop = game.shop(n)
            seen.append(tokens(shop.state(), shop.shown(), engine))
            seats.append(n)
            if critic:
                views.append(Turn(_mind).think(shop).view)
        _mind.play_round(game, loose, int(rng.integers(1 << 63)))
    if not seen:
        return None
    places = np.empty(game.players, int)
    places[list(table.standing)] = np.arange(1, game.players + 1)
    result = Positions.of(seen)
    if critic:
        guessed = judge().guess(Batch(views, _mind.vocabulary))
    else:
        guessed = result.critic
    return Positions(
        result.player, result.things, result.counts, places[seats],
        np.full(len(seen), seed), guessed.astype(np.float32),
    )  # fmt: skip
