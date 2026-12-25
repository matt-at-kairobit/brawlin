"""How well each version of the bot does, from its game logs.

    for line in report(load("logs", catalog)):
        print(line)

Everything is worked out again from the raw messages, so a better measure also
applies to old games. Lower placements are better. See docs/win-rate.md.
"""

import random
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from . import journal
from .catalog import CardParams
from .evaluate import Evaluator

SHOWN_ROUNDS = (4, 6, 8, 10, 12)  # for board strength
ENOUGH = 5  # games before a margin means anything
SHUFFLES = 5000
CLEAR = 0.05  # how rarely chance alone may give such a difference


@dataclass(frozen=True)
class Game:
    strategy: str
    version: str
    label: str
    at: str  # when it started, in UTC
    placement: int | None  # None if it was not finished
    rounds: int
    seconds: float
    error: str | None = None
    fights: Counter = field(default_factory=Counter)  # won, lost and drawn
    moves: Counter = field(default_factory=Counter)  # by kind
    ignored: int = 0  # moves the server did not answer
    rejoins: int = 0
    strength: dict[int, float] = field(default_factory=dict)  # at each turn's end


def read_game(path: str | Path, catalog: dict[int, CardParams]) -> Game:
    """The result of one log. Without an end, the program itself was stopped."""
    records = list(journal.read(path))
    if not records or records[0]["type"] != "start":
        raise ValueError(f"{path} is not a game log")
    start, end = records[0], records[-1]
    if end["type"] != "end":
        end = {
            "t": end["t"], "placement": None, "round": 0,
            "error": "still playing, or cut short",
        }  # fmt: skip
    rate, strength, me, last = Evaluator(catalog), {}, "", 0
    for record, state in journal.replay(path):
        me, last = state.me or me, max(last, state.round)
        if record["moment"] == "turn end":
            strength[state.round] = rate.board(state.board.values())
    fights, moves = Counter(), Counter()
    ignored = rejoins = 0
    for record in records:
        if record["type"] == "received" and record["name"] == "BrawlComplete":
            result = record["fields"]
            won = "won" if result["winner"] == me else "lost"
            fights["drawn" if result["draw"] else won] += 1
        elif record["type"] == "move":
            if record.get("ignored"):
                ignored += 1
            else:
                moves[record["kind"]] += 1
        elif record["type"] == "rejoin":
            rejoins += 1
    return Game(
        start.get("strategy", "unknown"), start.get("strategy_version", "-"),
        start.get("label") or "", start["at"], end["placement"],
        max(last, end["round"]), end["t"], end["error"],
        fights, moves, ignored, rejoins, strength,
    )  # fmt: skip


def load(folder: str | Path, catalog: dict[int, CardParams]) -> list[Game]:
    """Every game logged in a folder, oldest first."""
    games = [read_game(path, catalog) for path in Path(folder).glob("*.jsonl")]
    return sorted(games, key=lambda game: game.at)


def by_version(games: Iterable[Game]) -> dict[tuple[str, str], list[Game]]:
    """Games of the same strategy and version, in order of their first game."""
    groups: dict[tuple[str, str], list[Game]] = {}
    for game in games:
        groups.setdefault((game.strategy, game.version), []).append(game)
    return groups


def margin(values: list[float]) -> float | None:
    """The 95% margin of error of their mean, or None with too few."""
    if len(values) < ENOUGH:
        return None
    free = len(values) - 1
    # Close to Student's t, which the standard library lacks.
    return (1.96 + 2.4 / free + 2.8 / free**2) * stdev(values) / sqrt(len(values))


def rate_range(hits: int, total: int) -> tuple[float, float]:
    """The 95% range for a rate (Wilson), sensible for few games too."""
    z = 1.96
    middle = (hits + z * z / 2) / (total + z * z)
    spread = z * sqrt(hits * (total - hits) / total + z * z / 4) / (total + z * z)
    return max(0.0, middle - spread), min(1.0, middle + spread)


def chance(first: list[float], second: list[float]) -> float:
    """How often dealing these values out at random gives as big a difference."""
    pooled, size, rng = first + second, len(first), random.Random(0)
    seen = abs(mean(first) - mean(second)) - 1e-9
    hits = 0
    for _ in range(SHUFFLES):
        rng.shuffle(pooled)
        hits += abs(mean(pooled[:size]) - mean(pooled[size:])) >= seen
    return (hits + 1) / (SHUFFLES + 1)


def report(games: list[Game]) -> Iterator[str]:
    groups = by_version(games)
    if not groups:
        yield "No games yet."
    for (strategy, version), group in groups.items():
        yield from _describe(strategy, version, group)
        yield ""
    # Each version against the one before it, of the same strategy.
    latest: dict[str, tuple[str, list[int]]] = {}
    for (strategy, version), group in groups.items():
        places = _places(group)
        if not places:
            continue
        if strategy in latest:
            yield _compare(strategy, *latest[strategy], version, places)
        latest[strategy] = version, places


def _places(group: list[Game]) -> list[int]:
    return [game.placement for game in group if game.placement]


def _describe(strategy: str, version: str, group: list[Game]) -> Iterator[str]:
    labels = ", ".join(dict.fromkeys(game.label for game in group if game.label))
    if strategy == "unknown":
        labels = "games from before versions were logged"
    yield f"{strategy} {version}{f' ({labels})' if labels else ''}"
    done = [game for game in group if game.placement]
    failed = len(group) - len(done)
    yield f"  games      {len(done)} finished, {failed} not finished"
    if done:
        places = _places(done)
        extra = margin(places)
        spread = f" +/- {extra:.1f}" if extra is not None else " (too few for a margin)"
        yield f"  placement  {mean(places):.1f} on average{spread}"
        counts = Counter(places)
        listed = ", ".join(f"{p}: {counts[p]}" for p in range(1, 9) if counts[p])
        yield f"             by place {listed}"
        yield f"  won        {_rate(counts[1], len(done))}"
        yield f"  top 4      {_rate(sum(p <= 4 for p in places), len(done))}"
        fights = sum((game.fights for game in done), Counter())
        if total := fights.total():
            yield (
                f"  fights     {fights['won'] / total:.0%} won of {total}, "
                f"{total / len(done):.1f} a game"
            )
        shown = []
        for number in SHOWN_ROUNDS:
            found = [g.strength[number] for g in done if number in g.strength]
            if found:
                shown.append(f"round {number}: {mean(found):.0f} ({len(found)})")
        if shown:
            yield f"  strength   {', '.join(shown)}"
        rolls, buys = (mean(g.moves[kind] for g in done) for kind in ("roll", "buy"))
        length = mean(g.rounds for g in done), mean(g.seconds for g in done) / 60
        yield (
            f"  a game     {length[0]:.1f} rounds, {length[1]:.0f} minutes, "
            f"{buys:.0f} buys, {rolls:.0f} rolls"
        )
    ignored, rejoins = sum(g.ignored for g in group), sum(g.rejoins for g in group)
    if ignored or rejoins:
        yield f"  trouble    {ignored} moves ignored, {rejoins} rejoins"
    for error, count in Counter(g.error for g in group if g.error).items():
        yield f"  stopped    {count}x {error}"


def _rate(hits: int, total: int) -> str:
    low, high = rate_range(hits, total)
    return f"{hits / total:.0%} ({hits} of {total}), likely {low:.0%} to {high:.0%}"


def _compare(
    strategy: str, old: str, before: list[int], new: str, after: list[int]
) -> str:
    text = f"{strategy} {old} -> {new}: "
    if min(len(before), len(after)) < ENOUGH:
        return text + f"needs at least {ENOUGH} finished games of each"
    change = mean(after) - mean(before)
    size = f"{abs(change):.1f} places {'better' if change < 0 else 'worse'}"
    odds = chance(before, after)
    if odds < CLEAR:
        return text + f"{size}, more than chance (p = {odds:.3f})"
    return text + f"{size}, but that could be chance (p = {odds:.2f})"
