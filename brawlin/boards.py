"""What do the boards look like that win?

    boards = winners("player", 200, "data/cards.json", {"player": "data/player.pt"})
    for line in report(boards):
        print(line)

Plays games in the compiled engine, by players as in self_play.py, and keeps the table of
each winner as it was at the end. See docs/player.md.
"""

import multiprocessing
import os
import random
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from . import self_play
from .duel import NEEDS
from .self_play import SEATS, SIDES, Match
from .tokens import AT, KINDS, PLAYER, tokens

AT_ONCE = 8  # games in one job
FRONT = 4  # slots
SIDES_OF = "Good", "Evil"  # nearly everyone is one of them, so they say little
COMMON = 15  # cards to list


@dataclass(frozen=True)
class Unit:
    slot: int  # from 1
    name: str
    golden: bool
    attack: int
    health: int
    tribes: tuple[str, ...]

    def __str__(self) -> str:
        return f"{self.name}{'*' * self.golden} {self.attack}/{self.health}"


@dataclass(frozen=True)
class Board:
    seed: int
    side: str
    hero: str
    round: int
    level: int
    health: int
    units: tuple[Unit, ...]
    treasures: tuple[str, ...]


def play(seeds: Sequence[int], side: str, against: str) -> tuple[list[Board], int]:
    """The winners' boards of these games, and how many the engine could not finish."""
    found = []

    def ended(match: Match, game) -> None:
        winner = match.standing[0]
        found.append(_board(match, winner, game.table().round, game.shop(winner)))

    matches = []
    for seed in seeds:
        mine = random.Random(seed).sample(range(SEATS), SEATS // 2)
        sides = [side if n in mine else against for n in range(SEATS)]
        matches.append(Match(seed, sides))
    self_play.play(matches, ended=ended)
    return found, sum(not match.standing for match in matches)


def _board(match: Match, seat: int, round: int, shop) -> Board:
    seen = tokens(shop.state(), shop.shown(), shop.engine)
    cards = list(shop.engine.catalog.values())
    player = dict(zip(PLAYER, seen.player.tolist(), strict=True))
    hero, units, treasures = "", [], []
    for thing in seen.things.tolist():
        kind, card = KINDS[thing[AT["kind"]]], cards[thing[AT["card"]] - 1]
        if kind == "hero":
            hero = card.name
        elif kind == "treasure":
            treasures.append(card.name)
        elif kind == "board":
            stats = thing[AT["shown attack"]], thing[AT["shown health"]]
            slot, tribes = thing[AT["slot"]] + 1, tuple(sorted(card.subtypes))
            units.append(Unit(slot, card.name, card.golden, *stats, tribes))
    units.sort(key=lambda unit: unit.slot)
    return Board(
        match.seed, match.sides[seat], hero, round, player["level"], player["health"],
        tuple(units), tuple(treasures),
    )  # fmt: skip


def winners(
    side: str,
    games: int,
    cards: str | Path,
    networks: dict[str, str | Path],
    against: str | None = None,
    device: str = "cpu",
    workers: int = 8,
    first: int = 0,
) -> tuple[list[Board], int]:
    """The winners' boards in the order of the games, and how many games failed. `side`
    plays on every seat, or on four of eight `against` another."""
    against = against or side
    if not {side, against} <= set(SIDES):
        raise ValueError(f"the players are {', '.join(SIDES)}")
    needed = {NEEDS[name] for name in (side, against) if name in NEEDS}
    networks = {name: networks[name] for name in sorted(needed)}
    for path in networks.values():
        if not Path(path).exists():
            raise FileNotFoundError(f"there is no {path}")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    seeds = range(first, first + games)
    size = max(1, min(AT_ONCE, -(-games // workers)))
    jobs = [seeds[n : n + size] for n in range(0, games, size)]
    with ProcessPoolExecutor(
        max(1, min(workers, len(jobs))), multiprocessing.get_context("spawn"),
        self_play.prepare, (cards, networks, device),
    ) as pool:  # fmt: skip
        parts = [pool.submit(play, part, side, against) for part in jobs]
        done = [part.result() for part in parts]
    boards = sorted((b for found, _ in done for b in found), key=lambda b: b.seed)
    return boards, sum(failed for _, failed in done)


def report(boards: Sequence[Board], show: int = 5) -> Iterator[str]:
    """For each kind of player that won: what its boards have in common, and `show` of
    them in full."""
    for side, count in Counter(board.side for board in boards).most_common():
        mine = [board for board in boards if board.side == side]
        yield f"{side}: {count} of {len(boards)} games won"
        yield (
            f"  usually round {median(b.round for b in mine):g}, "
            f"level {mean(b.level for b in mine):.1f}, "
            f"{mean(len(b.units) for b in mine):.1f} characters, "
            f"{mean(sum(u.golden for u in b.units) for b in mine):.1f} of them upgraded, "
            f"attack {median(sum(u.attack for u in b.units) for b in mine):g} "
            f"and health {median(sum(u.health for u in b.units) for b in mine):g} in all"
        )
        names = Counter(n for b in mine for n in {u.name for u in b.units})
        yield "  characters: " + _shares(names, count)
        names = Counter(n for b in mine for n in set(b.treasures))
        yield "  treasures: " + _shares(names, count)
        yield "  largest tribe: " + _shares(Counter(map(_largest, mine)), count)
        for board in mine[:show]:
            yield ""
            yield from _shown(board)
        yield ""


def _shares(found: Counter, count: int) -> str:
    return ", ".join(f"{name} {n / count:.0%}" for name, n in found.most_common(COMMON))


def _largest(board: Board) -> str:
    tribes = Counter(t for u in board.units for t in u.tribes if t not in SIDES_OF)
    if not tribes:
        return "none"
    # The first by name of those that are equally large, so that it does not vary.
    tribe, size = min(tribes.items(), key=lambda item: (-item[1], item[0]))
    return f"{size} {tribe}"


def _shown(board: Board) -> Iterator[str]:
    yield (
        f"  {board.hero}, round {board.round}, level {board.level}, "
        f"{board.health} health (game {board.seed})"
    )
    front = [str(unit) for unit in board.units if unit.slot <= FRONT]
    back = [str(unit) for unit in board.units if unit.slot > FRONT]
    for name, row in (("front", front), ("back", back), ("treasures", board.treasures)):
        yield f"    {name}: {', '.join(row) or 'none'}"
