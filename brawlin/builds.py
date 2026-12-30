"""Players who go for one build from the start.

A build is a theme of themes.py. Who is committed to one chooses like the player, but
every option that brings a card of the build gets likelier, by exp(pull), and every one
that gives such a card away less likely. The network still decides everything else.
self_play.py asks this for the seats in `Match.builds`; commitment.py measures how far
they get. See docs/player.md.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .fast import Engine
from .learned import KINDS
from .protocol import Zone
from .themes import THEMES, members, treasures, versions
from .tokens import AT, Tokens, cards_at
from .tokens import KINDS as THINGS

BUILDS = tuple(name for name, theme in THEMES.items() if theme.most > 1)
PULL = 8.0
SINCE = 3  # the round; before it, nobody has seen enough to choose
ENOUGH = 4  # characters of a build, and one that it is about: the rest comes by itself
LONGEST = 3  # rounds that someone goes for it. More, and few games go on after it
ABOUT = 1.5  # how much more a card counts that the build is about
GETTING = [KINDS.index(kind) for kind in ("buy", "keep", "play", "pick")]
SELLING = KINDS.index("sell")
HERE = [THINGS.index(kind) for kind in ("board", "hand", "shop", "pick")]


@dataclass(frozen=True)
class Build:
    name: str
    pull: float = PULL
    since: int = SINCE
    seen: bool = False  # only while a card that it is about is in the shop or ours
    enough: int = 0  # so many of its characters, and it plays on freely; 0 is never

    def there(self, made: tuple[int, int, int], rounds: int) -> bool:
        """Whether that is enough, by what `count` says, or it took too long."""
        if not self.enough:
            return False
        return rounds >= LONGEST or (made[0] >= self.enough and made[2] > 0)


@lru_cache(maxsize=32)
def weights(engine: Engine, name: str) -> np.ndarray:
    """What each card counts for a build, by its number from 1; 0 stands for no card."""
    about, others = members(engine, name)
    found = np.zeros(len(engine.catalog) + 1)
    for numbers, weight in ((others, 1.0), (about, ABOUT)):
        for number in numbers:
            found[[one + 1 for one in versions(engine, number)]] = weight
    found[[one + 1 for one in treasures(engine, name)]] = ABOUT
    return found


def pulled(
    build: Build, round: int, seen: Tokens, rows: np.ndarray, chances, engine: Engine
) -> np.ndarray | None:
    """The chances of these options (tokens.about) for someone who wants the build, or
    None if it is not the time for it."""
    if round < build.since or not build.pull:
        return None
    cards = np.concatenate([[0], seen.things[:, AT["card"]]])
    worth = weights(engine, build.name)[cards]
    if build.seen and not (worth[1:][np.isin(seen.things[:, 0], HERE)] == ABOUT).any():
        return None
    chances = np.asarray(chances, float)
    kind, card, target = rows.T
    # The target is a character that has to go for it.
    change = np.where(np.isin(kind, GETTING), worth[card] - worth[target], 0.0)
    change = np.where(kind == SELLING, -worth[card], change)
    raised = build.pull * change
    new = chances * np.exp(raised - raised.max())
    return new / new.sum()


def bringing(engine: Engine, name: str, seen: Tokens, rows: np.ndarray) -> list[int]:
    """The options that bring a card of the build."""
    cards = np.concatenate([[0], seen.things[:, AT["card"]]])
    kind, card, _ = rows.T
    found = np.isin(kind, GETTING) & (weights(engine, name)[cards[card]] > 0)
    return np.flatnonzero(found).tolist()


def count(engine: Engine, name: str, state: Sequence[int]) -> tuple[int, int, int]:
    """How many characters on the board belong to the build, how many there are, and how
    many of them it is about."""
    start, wide = cards_at(state)
    rows = range(start, start + state[start - 1] * wide, wide)
    board = [state[row] + 1 for row in rows if state[row + 1] == Zone.CHARACTER]
    found = weights(engine, name)[board]
    return int((found > 0).sum()), len(board), int((found == ABOUT).sum())
