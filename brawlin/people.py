"""How do a player's boards do against those that people had in the same round?

    python -m brawlin people --player data/player.pt --placer data/placer.pt

Recordings of games against people show both boards of each of our fights. A player plays
games of its own in the compiled engine, and every board it ends a turn with fights all
of people's boards of that round. So nobody has to play on with a board that is not
theirs, and no round is compared with another. See docs/people.md.
"""

import multiprocessing
import os
import random
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import abilities, practice, self_play, session
from .boards import Board, Unit, _largest, _shown
from .catalog import CardParams
from .fast import TRIBES, Engine
from .fast_shop import FastShop
from .fight import Fighter, Side, unknown
from .protocol import Message, Zone
from .replay import recorded
from .self_play import SIDES, Match

# Where the game keeps a recording of every match.
FOLDER = Path.home() / "AppData/LocalLow/Good Luck Games/Storybook Brawl"
AT_ONCE = 4  # games in one job
TIMES = 4  # fights for each pair of boards
BANDS = (("1-3", 1, 3), ("4-6", 4, 6), ("7-9", 7, 9), ("10-12", 10, 12), ("13+", 13, 99))
LATE = 8  # the round from which boards are worth a look
AGAIN = 2000  # samples of the games, for the margin
EYE = "Eye of Ares"


@dataclass(frozen=True)
class Faced:
    """A board that a person fought with."""

    game: int
    round: int
    ours: bool  # of whoever made the recording
    side: Side
    unknown: frozenset[str] = frozenset()  # cards on it that the engine ignores


def faced(messages: Iterable[Message], catalog: dict, game: int = 0) -> list[Faced]:
    """All boards of a recorded game, without those of bots and of players who were out
    already: their boards stay as they were."""
    found = []
    for fight in recorded(messages):
        sides = [fight.side(0, catalog), fight.side(1, catalog)]
        end = fight.end
        for index, (player, side) in enumerate(zip(fight.players, sides, strict=True)):
            lost = end.damage if end.winner == 1 - index else 0
            if practice.is_bot(player.id) or player.health + lost <= 0:
                continue
            other = sides[1 - index].count(EYE)
            strange = frozenset(unknown(side))
            found.append(
                Faced(game, fight.round, index == 0, _eyes(side, -other), strange)
            )
    return found


def from_files(files: Iterable[Path], catalog: dict) -> tuple[list[Faced], int]:
    """The boards of all games against people among these, and how many games it were.
    One bot in a game is fine, as a person may have left."""
    found, games = [], 0
    for path in files:
        messages = [e.message for e in session.load(path).events if e.from_server]
        if len(bots(messages)) > 1:
            continue
        if some := faced(messages, catalog, games):
            found += some
            games += 1
    return found, games


def bots(messages: Iterable[Message]) -> set[str]:
    ids = set()
    for message in messages:
        players = [p for p in message.fields.values() if hasattr(p, "hero_template")]
        ids |= {player.id for player in players if practice.is_bot(player.id)}
    return ids


def _eyes(side: Side, count: int) -> Side:
    """The board with the attack that so many Eyes of Ares on the other side give, or
    without it. It is the one thing of the others that shows in a board."""
    if not count:
        return side
    side = deepcopy(side)
    for fighter in side.fighters:
        attack, health = abilities.doubled(fighter, 5 * abs(count), 0)
        sign = 1 if count > 0 else -1
        fighter.attack += sign * attack
        fighter.health += sign * health
        fighter.full += sign * health
    return side


def side_of(shop: FastShop) -> Side:
    """What Shop.side tells, of a compiled shop."""
    cards, row = list(shop.engine.catalog.values()), iter(shop.state())

    def take(count: int) -> list[int]:
        return [next(row) for _ in range(count)]

    def listed() -> list[int]:
        return take(next(row))

    def card(number: int) -> CardParams | None:
        return None if number < 0 else cards[number]

    start = take(25)  # as fast_shop.state lays it out
    hero, level, monsters, royals = card(start[0]), start[3], start[19], start[24]
    take(1)  # the moves left
    spells = [cards[n] for n in listed()]
    listed(), listed()
    take(5 * next(row))
    fighters, hand, treasures = [], [], []
    for shown in shop.shown()[: next(row)]:
        number, zone, slot, attack, health, more, extra = take(7)
        _, _, _, quest, tribes, _, _ = take(7)
        params = cards[number]
        if zone == Zone.TREASURE:
            treasures.append((slot, params))
        elif zone in (Zone.CHARACTER, Zone.HAND) and params.type == "Character":
            names = params.subtypes
            if tribes >= 0:
                names = [name for name, bit in TRIBES.items() if tribes & bit]
            stats = attack + more, health + extra
            if zone == Zone.CHARACTER:
                stats = shown[:2]
            one = Fighter(params, *stats, slot, frozenset(names), quest=quest)
            (fighters if zone == Zone.CHARACTER else hand).append(one)
    for some in (fighters, hand):
        some.sort(key=lambda one: one.slot)
    treasures = [params for _, params in sorted(treasures, key=lambda one: one[0])]
    return Side(fighters, level, treasures, spells, hero, hand, monsters, royals)


# The fights


_people: list[Faced] = []  # in each process


def prepare(people: list[Faced], cards, networks: dict, device: str) -> None:
    global _people
    _people = people
    self_play.prepare(cards, networks, device)


def play(seeds: Sequence[int], side: str, times: int = TIMES) -> tuple[np.ndarray, int]:
    """What the boards of these games did against each of people's: fights, wins, draws,
    damage dealt and taken. And how many games the engine could not finish."""
    mine: list[tuple[int, Side]] = []

    def watch(match: Match, round: int, shop: FastShop) -> None:
        mine.append((round, side_of(shop)))

    matches = [Match(seed, [side] * self_play.SEATS) for seed in seeds]
    self_play.play(matches, watch=watch)
    rounds: dict[int, list[Side]] = {}
    for round, board in mine:
        rounds.setdefault(round, []).append(board)
    luck = random.Random(f"{list(seeds)}")
    table = np.zeros((len(_people), 5), np.int64)
    for row, one in zip(table, _people, strict=True):
        for board in rounds.get(one.round, ()):
            row += against(self_play._mind.engine, board, one.side, times, luck)
    return table, sum(not match.standing for match in matches)


def against(engine: Engine, mine: Side, theirs: Side, times: int, luck) -> list[int]:
    one, other = _eyes(mine, theirs.count(EYE)), _eyes(theirs, mine.count(EYE))
    odds = engine.odds(one, other, times, luck.getrandbits(64))
    return [times, odds.wins[0], odds.draws, odds.damage[1], odds.damage[0]]


def measure(
    people: list[Faced],
    side: str,
    games: int,
    cards: str | Path,
    networks: dict[str, str | Path],
    device: str = "cpu",
    workers: int = 8,
    first: int = 0,
) -> tuple[np.ndarray, int]:
    """`play` for this many games, in processes of their own."""
    if side not in SIDES:
        raise ValueError(f"the players are {', '.join(SIDES)}")
    if not people:
        raise ValueError("there are no boards of people")
    networks = self_play.needed([side], networks)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    seeds = range(first, first + games)
    size = max(1, min(AT_ONCE, -(-games // workers)))
    jobs = [seeds[n : n + size] for n in range(0, games, size)]
    table, failed = np.zeros((len(people), 5), np.int64), 0
    with ProcessPoolExecutor(
        max(1, min(workers, len(jobs))), multiprocessing.get_context("spawn"), prepare,
        (people, cards, networks, device),
    ) as pool:  # fmt: skip
        for job in as_completed([pool.submit(play, part, side) for part in jobs]):
            some, bad = job.result()
            table, failed = table + some, failed + bad
    return table, failed


# What came out


def won(table: np.ndarray) -> np.ndarray:
    """The share of the fights that the player won, a draw being half of one. Not a
    number where there were none."""
    with np.errstate(invalid="ignore"):
        return (table[:, 1] + table[:, 2] / 2) / table[:, 0]


def report(people: list[Faced], table: np.ndarray, show: int = 5) -> Iterator[str]:
    share, met = won(table), table[:, 0] > 0
    yield "the player's fights won, each board of people counting the same"
    for ours, name in ((False, "opponents"), (True, "whoever made the recordings")):
        mine = np.array([one.ours == ours for one in people], bool) & met
        if not mine.any():
            continue
        yield f"against {name}:"
        for title, low, high in BANDS:
            chosen = mine & np.array([low <= one.round <= high for one in people], bool)
            if chosen.any():
                yield f"  rounds {title}: {_line(people, table, share, chosen)}"
        for round in sorted({one.round for one in people}):
            chosen = mine & np.array([one.round == round for one in people], bool)
            if chosen.any():
                yield f"    round {round}: {_line(people, table, share, chosen)}"
    hardest = {}  # only one of each person's boards: the others are much like it
    for n in sorted(np.flatnonzero(met), key=lambda n: (share[n], n)):
        if (one := people[n]).round >= LATE:
            who = one.game, one.ours, one.side.hero and one.side.hero.name
            hardest.setdefault(who, n)
    for n in list(hardest.values())[:show]:
        board = _board(people[n])
        who = "ours" if people[n].ours else "an opponent's"
        yield ""
        yield f"{who}, beaten {share[n]:.0%} of the time, {_largest(board)}"
        yield from _shown(board)


def _line(people, table, share, chosen) -> str:
    rows = np.flatnonzero(chosen)
    games = np.array([people[n].game for n in rows])
    low, high = _margin(share[rows], games)
    damage = ((table[rows, 3] - table[rows, 4]) / table[rows, 0]).mean()
    text = f"{share[rows].mean():.0%} ({low:.0%} to {high:.0%})"
    return f"{text}, health ahead {damage:+.1f} a fight, {len(rows)} boards"


def _margin(values: np.ndarray, games: np.ndarray) -> tuple[float, float]:
    """Of the average, with whole games drawn again: boards of one game are alike."""
    rng, found = np.random.default_rng(1), np.unique(games)
    sums = np.array([values[games == game].sum() for game in found])
    counts = np.array([(games == game).sum() for game in found])
    drawn = rng.integers(len(found), size=(AGAIN, len(found)))
    means = sums[drawn].sum(1) / counts[drawn].sum(1)
    low, high = np.quantile(means, (0.025, 0.975))
    return float(low), float(high)


def _board(one: Faced) -> Board:
    side = one.side
    units = tuple(
        Unit(
            f.slot + 1, f.name, f.golden, f.attack, f.health,
            tuple(sorted(f.params.subtypes)),
        )
        for f in sorted(side.fighters, key=lambda f: f.slot)
    )  # fmt: skip
    names = tuple(treasure.name for treasure in side.treasures)
    hero = side.hero.name if side.hero else "nobody"
    return Board(one.game, "person", hero, one.round, side.level, 0, units, names)
