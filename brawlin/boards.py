"""What do the boards look like that win?

    boards = winners("player", 200, "data/cards.json", {"player": "data/player.pt"})
    for line in report(boards):
        print(line)

Plays games in the compiled engine, by players as in self_play.py, and keeps the table of
each winner as it was at the end. With a hero, someone has it in every game, and it is
the last table of that player, whatever the place. See docs/player.md.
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
from .fast_game import FastGame
from .game import playable
from .self_play import SEATS, SIDES, Match
from .shop import Stock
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
    place: int = 1


def play(
    seeds: Sequence[int], side: str, against: str, hero: str = ""
) -> tuple[list[Board], int]:
    """The winners' boards of these games, or those of whoever has this hero, and how
    many games the engine could not finish."""
    found, engine = [], self_play._mind.engine
    known = {one.name: one for one in playable(Stock(engine.catalog))}
    if hero and hero not in known:
        raise ValueError(f"no such hero: {hero}. There are {', '.join(sorted(known))}")

    def deal(match: Match) -> FastGame:
        others = random.Random(match.seed).sample(sorted(set(known) - {hero}), SEATS - 1)
        others.insert(match.seed % SEATS, hero)
        return FastGame(engine, match.seed, [known[name] for name in others])

    def ended(match: Match, game) -> None:
        seat = match.seed % SEATS if hero else match.standing[0]
        table = game.table()
        round = table.seats[seat].out or table.round
        found.append(_board(match, seat, round, game.shop(seat)))

    matches = []
    for seed in seeds:
        mine = random.Random(seed).sample(range(SEATS), SEATS // 2)
        sides = [side if n in mine else against for n in range(SEATS)]
        if hero:
            sides[seed % SEATS] = side
        matches.append(Match(seed, sides))
    self_play.play(matches, ended=ended, deal=deal if hero else None)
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
        tuple(units), tuple(treasures), match.standing.index(seat) + 1,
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
    hero: str = "",
) -> tuple[list[Board], int]:
    """The winners' boards in the order of the games, and how many games failed. `side`
    plays on every seat, or on four of eight `against` another. With a hero, the boards
    of a `side` that has it."""
    against = against or side
    if not {side, against} <= set(SIDES):
        raise ValueError(f"the players are {', '.join(SIDES)}")
    networks = self_play.needed((side, against), networks)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    seeds = range(first, first + games)
    size = max(1, min(AT_ONCE, -(-games // workers)))
    jobs = [seeds[n : n + size] for n in range(0, games, size)]
    with ProcessPoolExecutor(
        max(1, min(workers, len(jobs))), multiprocessing.get_context("spawn"),
        self_play.prepare, (cards, networks, device),
    ) as pool:  # fmt: skip
        parts = [pool.submit(play, part, side, against, hero) for part in jobs]
        done = [part.result() for part in parts]
    boards = sorted((b for found, _ in done for b in found), key=lambda b: b.seed)
    return boards, sum(failed for _, failed in done)


def of_hero(boards: Sequence[Board], show: int = 5) -> Iterator[str]:
    """How far a hero got, what its boards have in common, and the best in full."""
    wins = [board for board in boards if board.place == 1]
    if not boards:
        return
    yield (
        f"{boards[0].hero}: place {mean(b.place for b in boards):.2f} on average, "
        f"{len(wins)} of {len(boards)} games won"
    )
    for title, some in (("all boards", boards), ("boards that won", wins)):
        if some:
            yield f"{title}:"
            yield from _in_common(some)
    for board in sorted(boards, key=lambda b: b.place)[:show]:
        yield ""
        yield f"  place {board.place}:"
        yield from _shown(board)


def report(boards: Sequence[Board], show: int = 5) -> Iterator[str]:
    """For each kind of player that won: what its boards have in common, and `show` of
    them in full."""
    for side, count in Counter(board.side for board in boards).most_common():
        mine = [board for board in boards if board.side == side]
        yield f"{side}: {count} of {len(boards)} games won"
        yield from _in_common(mine)
        for board in mine[:show]:
            yield ""
            yield from _shown(board)
        yield ""


def _in_common(mine: Sequence[Board]) -> Iterator[str]:
    count = len(mine)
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
