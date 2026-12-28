"""Whole games against the bots of Practice mode, without the server.

    python -m brawlin practice trained --games 1000
    python -m brawlin practice player --player data/player.pt --device cuda:0

The bots' shops are unknown, but recorded Practice games show their boards, and how long
each of them lasted. So one player plays the shop as always, and meets in every round a
board that some Practice bot really had in that round. How the bots knock each other out
is taken from one recorded game. See docs/practice.md.
"""

import gzip
import json
import multiprocessing
import os
import random
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import journal, self_play, session
from .ahead import Rivals, written
from .fast_player import Turn
from .fast_search import Search
from .fast_shop import ACTS, FastShop
from .game import playable
from .learned import KINDS
from .placing import standing, units
from .protocol import Message, decode_named
from .replay import recorded
from .self_play import BETA, SIDES, TRIES, Match
from .shop import Stock
from .state import GameState

BOARDS = Path(__file__).with_name("practice.json.gz")
BOTS = 7
FEWEST = 15  # boards of a round; later rounds share theirs
AT_ONCE = 16  # games in one job, which ask the network together
LONGEST = 40  # rounds
END = KINDS.index("end turn")
BANDS = (("1-3", 1, 3), ("4-7", 4, 7), ("8-10", 8, 10), ("11-14", 11, 14), ("15+", 15, 99))


# What the recordings say


@dataclass
class Seen:
    """What one recorded game shows."""

    boards: list[tuple[int, bool, list]]  # round, whether the bot was still in, board
    left: list[int]  # bots that are still in after each round


def seen(messages: Iterable, catalog: dict) -> Seen | None:
    """Of a game against seven Practice bots, or nothing."""
    messages, state, health = list(messages), GameState(), {}
    for message in messages:
        state.apply(message)
        if state.round:
            health[state.round] = {
                id: player.health for id, player in state.players.items() if is_bot(id)
            }
    if not health or len(health[max(health)]) != BOTS:
        return None
    boards = []
    for fight in recorded(messages):
        bot = fight.players[1]
        if is_bot(bot.id):
            board = written(fight.side(1, catalog))
            boards.append((fight.round, bot.health > 0, board))
    left = [sum(one > 0 for one in health[n].values()) for n in sorted(health)]
    return Seen(boards, left)


def logged(path: str | Path) -> Iterator[Message]:
    """The messages of a log that our own bot wrote."""
    for record in journal.read(path):
        if record["type"] == "received":
            yield decode_named(bytes.fromhex(record["raw"]))[1]


def is_bot(player: str) -> bool:
    return player.startswith("bot-")


def packed(games: Sequence[Seen]) -> dict:
    """Boards by round, and the courses of the games that lasted until one bot was left:
    how many were still in after each round, and what the last one fought with."""
    last = max(number for game in games for number, _, _ in game.boards)
    rounds = [[] for _ in range(last)]
    for game in games:
        for number, _, board in game.boards:
            rounds[number - 1].append(board)
    while len(rounds) > 1 and len(rounds[-1]) < FEWEST:
        few = rounds.pop()
        rounds[-1] += few
    courses = []
    for game in games:
        final = [b for n, alive, b in game.boards if alive and game.left[n - 1] <= 1]
        if game.left[-1] <= 1 and final:
            courses.append({"left": game.left, "final": final})
    return {"boards": rounds, "courses": courses}


def learned(files: Iterable[Path], catalog: dict) -> dict:
    """What `save` keeps, from recordings and from logs of our bots."""
    found = []
    for path in files:
        if path.suffix == ".jsonl":
            messages = logged(path)
        else:
            messages = [e.message for e in session.load(path).events if e.from_server]
        found.append(seen(messages, catalog))
    if not any(found):
        raise ValueError("there is no game against Practice bots")
    return packed([game for game in found if game])


def save(found: dict, path: str | Path = BOARDS) -> None:
    Path(path).write_bytes(gzip.compress(json.dumps(found).encode(), mtime=0))


def load(path: str | Path = BOARDS) -> dict:
    return json.loads(gzip.decompress(Path(path).read_bytes()))


# Playing


class Solo:
    """A game for one, that self_play.py plays like any other: `FastGame` for a player
    whose rivals are recorded boards."""

    def __init__(self, seed: int):
        stock, self._any, courses = _tables
        self.rng, mind = random.Random(seed), self_play._mind
        hero = self.rng.choice(playable(stock))
        engine = mind.engine
        self._shop = FastShop(engine, hero, self.rng.getrandbits(64), hero.health)
        self._shop.next_round()
        self._left, self._final = self.rng.choice(courses)
        # Against the last bot, it takes as many wins as it took in the recording.
        # If we lost that, one more.
        self._wins = self._left.count(1) + (self._left[-1] == 1)
        self.place = 0  # until it is over
        self.fights: list[tuple[int, bool]] = []  # the round, and whether it was lost

    @property
    def waiting(self) -> list[int]:
        return [] if self.place else [0]

    @property
    def standing(self) -> tuple[int, ...]:
        return (0,)

    def table(self) -> SimpleNamespace:
        seat = SimpleNamespace(ready=False)
        return SimpleNamespace(round=self._round, over=bool(self.place), seats=[seat])

    @property
    def _round(self) -> int:
        return self._shop.state()[1]

    @property
    def health(self) -> int:
        return self._shop.state()[5]

    def shop(self, seat: int) -> FastShop:
        return self._shop

    def apply(self, seat: int, move: int) -> None:
        if ACTS[self._shop.moves()[move][0]] == "end turn":
            self._fight()
        else:
            self._shop.apply(move)

    def _fight(self) -> None:
        number, before = self._round, self.health
        left = self._left[min(number, len(self._left)) - 1]
        start = self._left[number - 2] if 2 <= number <= len(self._left) + 1 else BOTS
        last = number > len(self._left) or start <= 1
        search, turn = self._final if last else self._any, Turn(self_play._mind)
        end = next(n for n, o in enumerate(turn.options(self._shop)) if o[0] == END)
        line, = search.start(turn, self._shop, [self.rng.getrandbits(64)], [end])
        if len(board := units(line.shop)):
            line.place(standing(board))  # as they stand, whatever the rules say
        after = line.finish()
        out = isinstance(after, float)
        lost = out or after.state()[5] < before
        self.fights.append((number, lost))
        if out:
            self.place = 1 + (1 if last else max(left, 1))
            return
        self._shop = after
        if last:
            self._wins -= not lost
        over = self._wins <= 0 if last else left == 0
        if over or number >= LONGEST:
            self.place = 1


_tables = None  # in each process


def prepare(cards, networks: dict, device: str, tries: int, beta: float) -> None:
    global _tables
    self_play.prepare(cards, networks, device, tries, beta)
    engine, found = self_play._mind.engine, load()
    stock = Stock(engine.catalog)

    def against(boards: list) -> Search:
        return Search(engine, None, Rivals(stock, {"boards": boards, "ends": [0.0]}))

    courses = []
    for course in found["courses"]:
        left, final = course["left"], [[board] for board in course["final"]]
        # In the round that left one bot, and those after it. Then its last board stays.
        first = len(left) - len(final)
        courses.append((left, against([final[0]] * first + final)))
    _tables = stock, against(found["boards"]), courses


def play(seeds: Sequence[int], side: str) -> list[tuple[int, list[tuple[int, bool]]]]:
    """The place and the fights of each game that the engine could finish."""
    found = []

    def ended(match: Match, game: Solo) -> None:
        found.append((game.place, game.fights))

    matches = [Match(seed, [side]) for seed in seeds]
    self_play.play(matches, ended=ended, deal=lambda match: Solo(match.seed))
    return found


@dataclass
class Score:
    games: int = 0
    failed: int = 0
    places: list[int] = field(default_factory=list)
    fights: list[tuple[int, bool]] = field(default_factory=list)

    def lines(self) -> Iterator[str]:
        places = np.array(self.places)
        margin = 1.96 * places.std(ddof=1) / len(places) ** 0.5
        yield (
            f"{len(places)} games, average place {places.mean():.2f} +/- {margin:.2f}, "
            f"won {(places == 1).mean():.0%}, top 4 {(places <= 4).mean():.0%}, "
            f"failed {self.failed}"
        )
        for name, first, last in BANDS:
            lost = [bad for number, bad in self.fights if first <= number <= last]
            if lost:
                yield f"  rounds {name}: lost {np.mean(lost):.0%} of {len(lost)} fights"


def measure(
    side: str,
    games: int,
    cards: str | Path,
    networks: dict[str, str | Path],
    device: str = "cpu",
    workers: int = 8,
    first: int = 0,
    tries: int = TRIES,
    beta: float = BETA,
) -> Score:
    self_play.check_search(tries, beta)
    if side not in SIDES:
        raise ValueError(f"the players are {', '.join(SIDES)}")
    if games < 2 or workers < 1:
        raise ValueError("it takes at least two games and one worker")
    networks = self_play.needed([side], networks)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    seeds = range(first, first + games)
    size = max(1, min(AT_ONCE, -(-games // workers)))
    jobs = [seeds[n : n + size] for n in range(0, games, size)]
    score = Score()
    with ProcessPoolExecutor(
        min(workers, len(jobs)), multiprocessing.get_context("spawn"), prepare,
        (cards, networks, device, tries, beta),
    ) as pool:  # fmt: skip
        for job in as_completed([pool.submit(play, part, side) for part in jobs]):
            for place, fights in job.result():
                score.places.append(place)
                score.fights += fights
    score.games, score.failed = games, games - len(score.places)
    if len(score.places) < 2:
        raise RuntimeError("the engine could not finish these games")
    return score
