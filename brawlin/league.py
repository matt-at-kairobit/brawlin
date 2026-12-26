"""Bots play each other in memory, many games at once, and get ranked.

    entrants = [Entrant.parse(text) for text in ("shop", "royals", "shop:roll=1.5")]
    for record in play(entrants, 200, "data/cards.json", "data/league.jsonl"):
        print(record["game"])
    for line in report(load("data/league.jsonl")):
        print(line)

Results are added to one file, so that a new version also gets ranked against the ones
that played before it. See docs/league.md.
"""

import json
import os
import random
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, islice
from math import log10
from pathlib import Path
from statistics import mean, stdev

from . import catalog, harness
from .fight import Cards
from .game import Game, Player
from .policy import WEIGHTS, ShopPolicy
from .royals import RoyalsPolicy
from .shop import Stock
from .stats import margin

SEATS = 8
WORKERS = max(1, (os.cpu_count() or 2) // 2)  # leaves room for other work
MOST_FAILURES = 5  # crashed games before a run gives up
RESAMPLES = 200  # for the margins of the ratings
MIDDLE = 1500  # the average rating
SCALE = 400  # as in chess: this far ahead is 10 to 1
STEPS = 200
CLOSE = 1e-5
AHEAD = ("ahead.py", "judge.npz", "learned.py", "rivals.json.gz", "trained.npz")
# What decides how a game goes, besides the players.
ENGINE = (
    "abilities.py", "fight.py", "game.py", "moves.py", "shop.py", "shop_cards.py",
    "state.py",
)  # fmt: skip


class Chance:
    """Any legal move. It shows how much better than nothing the others are."""

    def __init__(self, cards, rng: random.Random):
        self.rng = rng

    def choose(self, state, moves):
        return self.rng.choice(moves)


def _learned(cards, rng: random.Random) -> Player:
    from .learned import LearnedPolicy  # the only one that needs numpy

    return LearnedPolicy(cards, rng)


def _trained(cards, rng: random.Random) -> Player:
    from .learned import TRAINED, LearnedPolicy, shipped

    return LearnedPolicy(cards, rng, shipped(TRAINED))


def _ahead(cards, rng: random.Random) -> Player:
    from .ahead import LookAhead

    return LookAhead(cards, rng)


PLAYERS = {
    "shop": ShopPolicy, "royals": RoyalsPolicy, "learned": _learned,
    "trained": _trained, "ahead": _ahead, "random": Chance,
}  # fmt: skip
FILES = {
    "royals": ("royals.py",),
    "learned": ("learned.py", "imitation.npz"),
    "trained": ("learned.py", "trained.npz"),
    "ahead": AHEAD,
}
WEIGHTED = ("shop", "royals")  # those that use the weights in habits.json


@dataclass(frozen=True)
class Entrant:
    strategy: str
    changes: tuple[tuple[str, float], ...] = ()  # to the weights in habits.json

    @classmethod
    def parse(cls, text: str) -> "Entrant":
        """A strategy, with changed weights if any: shop:roll=1.5,cast free=0"""
        strategy, _, rest = text.partition(":")
        if strategy not in PLAYERS:
            raise ValueError(f"no strategy {strategy!r}, only {', '.join(PLAYERS)}")
        changes = {}
        for part in filter(None, rest.split(",")):
            name, _, value = (piece.strip() for piece in part.partition("="))
            if name not in WEIGHTS or strategy not in WEIGHTED:
                raise ValueError(f"{strategy} has no weight {name!r}")
            try:
                changes[name] = float(value)
            except ValueError:
                raise ValueError(f"not a number: {part!r}") from None
        return cls(strategy, tuple(sorted(changes.items())))

    @property
    def name(self) -> str:
        """With the version, so that a changed bot counts as another one."""
        if self.strategy == "random":
            return "random"
        name = f"{self.strategy} {harness.version(FILES.get(self.strategy, ()))}"
        if self.changes:
            name += ":" + ",".join(f"{key}={value:g}" for key, value in self.changes)
        return name

    def player(self, cards, rng: random.Random) -> Player:
        if self.changes:
            return PLAYERS[self.strategy](cards, rng, dict(self.changes))
        return PLAYERS[self.strategy](cards, rng)


def engine_version(cards: str | Path) -> str:
    """Games by different rules or cards do not compare."""
    text = harness.fingerprint(ENGINE) + sha256(Path(cards).read_bytes()).hexdigest()
    return sha256(text.encode()).hexdigest()[:8]


def lineup(names: Sequence[str], rng: random.Random) -> list[str]:
    """Who sits where: everyone as often as the others, and chance fills the rest."""
    copies, rest = divmod(SEATS, len(names))
    seats = [*names] * copies + rng.sample(names, rest)
    rng.shuffle(seats)
    return seats


# Playing


def play(
    entrants: Sequence[Entrant],
    games: int,
    cards: str | Path,
    results: str | Path,
    workers: int = WORKERS,
) -> Iterator[dict]:
    """Play this many games more, and add each to the results as it ends.

    A game that crashes is recorded too, with the seed that plays it again.
    """
    # Taken now: the code may be edited while a long run is playing.
    names = {entrant.name: entrant for entrant in entrants}
    if len(names) < 2:
        raise ValueError("a league needs at least two different entrants")
    engine = engine_version(cards)
    first = 1 + max((record["game"] for record in load(results)), default=0)
    failures = 0
    Path(results).parent.mkdir(parents=True, exist_ok=True)
    todo = iter(range(first, first + games))
    with (
        open(results, "a", encoding="utf-8", newline="\n") as file,
        ProcessPoolExecutor(workers, initializer=_prepare, initargs=(cards,)) as pool,
    ):

        def start(number: int):
            seats = lineup(list(names), random.Random(f"lineup {number}"))
            players = [(name, names[name]) for name in seats]
            return pool.submit(_play_one, number, players)

        # Only a few wait in line, so that stopping does not take long.
        running = {start(number) for number in islice(todo, workers * 2)}
        try:
            while running:
                done, running = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    record = {"engine": engine} | future.result()
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    file.flush()
                    failures += "error" in record
                    yield record
                if failures >= MOST_FAILURES:
                    raise RuntimeError(f"{failures} games crashed, see {results}")
                running |= {start(number) for number in islice(todo, len(done))}
        finally:
            for future in running:
                future.cancel()


_tables = None  # in each worker: the stock and cards, which take a while to read


def _prepare(cards: str | Path) -> None:
    global _tables
    known = catalog.load(cards)
    _tables = known, Stock(known), Cards(known)


def _play_one(number: int, players: Sequence[tuple[str, Entrant]]) -> dict:
    known, stock, cards = _tables
    began = time.perf_counter()
    rng = random.Random(f"game {number}")
    bots = [
        entrant.player(known, random.Random(rng.getrandbits(64)))
        for _, entrant in players
    ]
    record = {"game": number}
    try:
        game = Game(stock, cards, bots, rng)
        game.play()
    except Exception as error:  # a bug in a bot or the engine: keep it to look into
        record["error"] = f"{type(error).__name__}: {error}"
        record["seats"] = [{"entrant": name} for name, _ in players]
    else:
        record["rounds"] = game.round
        record["seats"] = [
            {
                "entrant": name, "hero": seat.shop.hero.name, "place": seat.place,
                "out": seat.out,
            }
            for (name, _), seat in zip(players, game.seats, strict=True)
        ]  # fmt: skip
    record["seconds"] = round(time.perf_counter() - began, 2)
    return record


def load(results: str | Path) -> list[dict]:
    path = Path(results)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]


# Ranking

Beaten = Counter  # (winner, loser) -> how often the first was placed better


def beaten(record: dict) -> Beaten:
    """Every pair of seats in a game, except two of the same entrant."""
    found = Counter()
    for one, other in combinations(record["seats"], 2):
        if one["entrant"] != other["entrant"]:
            better, worse = sorted((one, other), key=lambda seat: seat["place"])
            found[better["entrant"], worse["entrant"]] += 1
    return found


def ratings(games: Iterable[Beaten], names: Sequence[str]) -> dict[str, float]:
    """How strong everyone is, by who was placed above whom (Bradley-Terry).

    Unlike the average place it does not depend on who else was at the table. Everyone
    also gets one win and one loss against an average player, so that someone who
    never loses still has a rating.
    """
    total = Counter()
    for game in games:
        total.update(game)
    wins = {name: 1.0 for name in names}
    met = {name: Counter() for name in names}
    for (better, worse), times in total.items():
        wins[better] += times
        met[better][worse] += times
        met[worse][better] += times
    strength = dict.fromkeys(names, 1.0)
    for _ in range(STEPS):
        new = {}
        for name in names:
            mine = strength[name]
            against = 2 / (mine + 1)
            for other, times in met[name].items():
                against += times / (mine + strength[other])
            new[name] = wins[name] / against
        change = max(abs(new[name] / strength[name] - 1) for name in names)
        strength = new
        if change < CLOSE:
            break
    points = {name: SCALE * log10(value) for name, value in strength.items()}
    middle = mean(points.values())
    return {name: MIDDLE + value - middle for name, value in points.items()}


def margins(games: Sequence[Beaten], names: Sequence[str]) -> dict[str, float]:
    """The 95% margins of the ratings, by drawing the games again (bootstrap)."""
    rng, found = random.Random(0), {name: [] for name in names}
    for _ in range(RESAMPLES):
        drawn = rng.choices(games, k=len(games))
        for name, value in ratings(drawn, names).items():
            found[name].append(value)
    return {name: 1.96 * stdev(values) for name, values in found.items()}


def lead(games: Iterable[dict], first: str, second: str) -> list[float]:
    """In each game with both, how many places the first was ahead on average.

    Places in one game depend on each other, so a game counts as one measurement.
    """
    leads = []
    for game in games:
        places = {first: [], second: []}
        for seat in game["seats"]:
            if seat["entrant"] in places:
                places[seat["entrant"]].append(seat["place"])
        if all(places.values()):
            leads.append(mean(places[second]) - mean(places[first]))
    return leads


def report(records: Sequence[dict], engine: str | None = None) -> Iterator[str]:
    """The ranking of the games by this version of the engine, or the latest one."""
    if not records:
        yield "No games yet."
        return
    engine = engine or records[-1]["engine"]
    current = [record for record in records if record["engine"] == engine]
    games = [record for record in current if "error" not in record]
    if older := len(records) - len(current):
        yield f"{older} games by other versions of the engine are left out."
    if crashed := len(current) - len(games):
        yield f"{crashed} games crashed:"
        errors = Counter(r["error"] for r in current if "error" in r)
        yield from (f"  {count}x {error}" for error, count in errors.items())
    if not games:
        yield "No finished games."
        return
    places: dict[str, list[int]] = {}
    for game in games:
        for seat in game["seats"]:
            places.setdefault(seat["entrant"], []).append(seat["place"])
    names, pairs = list(places), [beaten(game) for game in games]
    rated, sure = ratings(pairs, names), margins(pairs, names)
    names.sort(key=rated.get, reverse=True)
    width = max(map(len, names))
    yield f"{len(games)} games, {mean(g['rounds'] for g in games):.1f} rounds on average"
    yield ""
    yield f"{'':{width}}  rating         place  won   top 4  seats"
    for name in names:
        mine = places[name]
        yield (
            f"{name:{width}}  {rated[name]:4.0f} +/- {sure[name]:<4.0f} "
            f"{mean(mine):6.2f}  {mine.count(1) / len(mine):4.0%}  "
            f"{sum(p <= SEATS // 2 for p in mine) / len(mine):5.0%}  {len(mine):5}"
        )
    yield ""
    for better, worse in zip(names, names[1:]):
        yield _compare(better, worse, lead(games, better, worse))


def _compare(better: str, worse: str, leads: list[float]) -> str:
    text = f"{better} over {worse}: "
    extra = margin(leads)
    if extra is None:
        return text + f"only {len(leads)} games together, too few to say"
    text += f"{mean(leads):+.2f} places +/- {extra:.2f} in {len(leads)} games"
    if mean(leads) > extra:
        return text
    return text + ", no clear difference"
