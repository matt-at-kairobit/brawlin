"""How well do networks judge games that none of them has learned from?

    for line in report(judged(["player.pt", "value.pt"], 160, "data/cards.json")):
        print(line)

The first one plays new games as in the training, with its search. Then all of them say
at every searched decision where that player will end. A network that does much worse here
than its training says has learned its games by heart. See docs/player.md.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import catalog
from .fast import Engine
from .player import Player
from .player_training import CAST, GAMES, Players, improving
from .self_play import BETA, TRIES, Decisions, check_search
from .value import PLACES, Judge, explained
from .value_games import Positions

FIRST_SEED = 1 << 35  # no training uses these games
GUESS = "only the round"


@dataclass(frozen=True)
class Verdict:
    name: str
    surprise: float  # as "surprise, places" in the training: 0 is always right
    margin: float
    behind: float  # more surprised than the first one, in the same games
    behind_margin: float
    explained: dict[str, float]


def load(path: str | Path, engine: Engine, device: str) -> Judge:
    """A player, or a value network."""
    try:
        return Player.load(path, engine, device)
    except ValueError as error:
        if "another kind of network" not in str(error):
            raise
        return Judge.load(path, engine, device)


def judged(
    paths: Sequence[str | Path],
    games: int,
    cards: str | Path,
    devices: Sequence[str] = ("cpu",),
    workers: int = 8,
    first: int = 0,
    tries: int = TRIES,
    beta: float = BETA,
) -> tuple[Positions, list[Verdict]]:
    """The positions, and what each network makes of them. The first plays."""
    check_search(tries, beta)
    for path in paths:
        if not Path(path).exists():
            raise FileNotFoundError(f"there is no {path}")
    engine = Engine(catalog.load(cards))
    networks = [(str(path), load(path, engine, "cpu")) for path in paths]
    if not isinstance(networks[0][1], Player):
        raise ValueError(f"{paths[0]} cannot play: the first has to be a player")
    size = max(1, min(GAMES, games // workers))
    seeds = range(FIRST_SEED + first, FIRST_SEED + first + games)
    # They read the file themselves, which must stay as it is until they are done.
    with Players(
        "improve", cards, paths[0], workers, devices, 0, tries, beta
    ) as players:  # fmt: skip
        jobs = [
            players.pools[n // size % len(players.pools)].submit(
                improving, seeds[n : n + size], CAST
            )
            for n in range(0, games, size)
        ]
        parts = [part for job in jobs if (part := job.result()[0])]
    if not parts:
        raise RuntimeError("the engine could not finish any of these games")
    positions = Decisions.joined(parts).positions
    chances = []
    for name, judge in networks:
        there = type(judge)(judge.network, judge.cards, devices[0])
        chances.append((name, there.chances(positions), there.values(positions)))
        there.network.to("cpu")
    chances.append((GUESS, *_by_round(positions)))
    return positions, compared(chances, positions)


def _by_round(positions: Positions) -> tuple[np.ndarray, np.ndarray]:
    """How often each place followed in each round, in these very games: what somebody
    could know without looking at the table."""
    chances, values = np.empty((len(positions), PLACES)), np.empty(len(positions))
    for number in np.unique(positions.rounds):
        part = positions.rounds == number
        counts = np.bincount(positions.places[part] - 1, minlength=PLACES)
        chances[part] = counts / counts.sum()
        values[part] = positions.rewards[part].mean()
    return chances, values


def compared(
    chances: Sequence[tuple[str, np.ndarray, np.ndarray]], positions: Positions
) -> list[Verdict]:
    """From the chances of each place, and the values."""
    rows, found, first = np.arange(len(positions)), [], None
    for name, of_places, values in chances:
        true = of_places[rows, positions.places - 1]
        losses = -np.log(np.maximum(true, 1e-9))
        first = losses if first is None else first
        found.append(Verdict(
            name, float(losses.mean()), _margin(losses, positions.games),
            float((losses - first).mean()), _margin(losses - first, positions.games),
            explained(values, positions),
        ))  # fmt: skip
    return found


def _margin(numbers: np.ndarray, games: np.ndarray) -> float:
    """How far chance may have moved the mean. Decisions of one game share how it ended,
    so it is the games that count, and not the decisions."""
    _, of = np.unique(games, return_inverse=True)
    sums = np.bincount(of, numbers - numbers.mean())
    return float(1.96 * np.sqrt((sums**2).sum()) / len(numbers))


def report(result: tuple[Positions, list[Verdict]]) -> Iterator[str]:
    positions, verdicts = result
    count = len(np.unique(positions.games))
    yield f"{len(positions)} decisions of {count} new games, played by {verdicts[0].name}"
    for n, one in enumerate(verdicts):
        line = f"{one.name}: surprise, places {one.surprise:.3f} +/- {one.margin:.3f}"
        if n:
            line += f" ({one.behind:+.3f} +/- {one.behind_margin:.3f} against the first)"
        shares = " ".join(f"{name}: {part:.3f}" for name, part in one.explained.items())
        yield f"{line}, explained {shares}"
