"""Does a search play better with one judge than with another?

    for now in duel("network", "critic", 400, "data/cards.json", "data/value.pt"):
        print(now)

Four seats play one way and four the other: `network` and `critic` search with that
judge, `trained` does not search. Every game is played twice with the seats swapped, so
that both sides get the same heroes. Needs numpy, and torch for the network.
See docs/value.md.
"""

import multiprocessing
import os
import random
from collections.abc import Generator, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import catalog
from .ahead import LEAST
from .fast import Engine
from .fast_game import FastGame
from .fast_player import Mind, Turn
from .fast_search import Search
from .learned import TRAINED, favourite, shipped
from .tokens import tokens

SIDES = "network", "critic", "trained"
SEATS = 8
WORLDS = 16  # for each option
MOST = 3  # options that are tried
AT_ONCE = 8  # pairs of games in one job, which ask the network together

_mind = _search = _judge = None  # in each process


def prepare(cards: str | Path, network: str | Path | None, device: str) -> None:
    global _mind, _search, _judge
    engine = Engine(catalog.load(cards))
    _mind, _search = Mind(engine, shipped(TRAINED)), Search(engine)
    if network:
        import torch

        from .value import Judge

        torch.set_num_threads(1)  # there are many processes
        _judge = Judge.load(network, engine, device)


def chosen(values: np.ndarray) -> int:
    """The row to play, by the rule of ahead.py: another than the first has to be better
    by more than chance explains."""
    ahead = values - values[0]
    lead, best = 0.0, 0
    certain = ahead.std(axis=1, ddof=1) / ahead.shape[1] ** 0.5
    for n in range(1, len(values)):
        if ahead[n].mean() > max(certain[n], lead):
            best, lead = n, ahead[n].mean()
    return best


def _game(seed: int, sides: Sequence[str], counts: dict) -> Generator:
    """Plays a game. Yields positions for the network and is sent their values.
    Returns the seats, best first."""
    rng, game = random.Random(seed), FastGame(_mind.engine, seed)
    turns = [Turn(_mind) for _ in sides]
    while waiting := game.waiting:
        for seat in waiting:
            shop, turn, side = game.shop(seat), turns[seat], sides[seat]
            if side == "trained" or turn.ending(shop):
                game.apply(seat, turn.choose(shop))
                continue
            thought = turn.think(shop)
            first = favourite(thought.view, thought.chances)
            order = map(int, np.argsort(-thought.chances))
            others = [n for n in order if n != first and thought.chances[n] >= LEAST]
            tried = [first, *others[: MOST - 1]]
            best = 0
            if len(tried) > 1:
                worlds = [rng.getrandbits(64) for _ in range(WORLDS)]
                if side == "critic":
                    values = _search.values(turn, shop, worlds, tried)
                else:
                    values = yield from _asked(turn, shop, worlds, tried)
                best = chosen(values)
                looked, changed = counts.get(side, (0, 0))
                counts[side] = looked + 1, changed + (best > 0)
            game.apply(seat, turn.take(shop, tried[best]))
    return game.standing


def _asked(turn, shop, worlds, tried) -> Generator:
    ends = _search.ends(turn, shop, worlds, tried)
    flat = [end for row in ends for end in row]
    # A number is what being knocked out is worth.
    alive = [n for n, end in enumerate(flat) if not isinstance(end, float)]
    values = np.array([0.0 if n in set(alive) else flat[n] for n in range(len(flat))])
    if alive:
        shops = [flat[n] for n in alive]
        values[alive] = yield [
            tokens(end.state(), end.shown(), _mind.engine) for end in shops
        ]
    return values.reshape(len(tried), -1)


def play(seeds: Sequence[int], one: str, other: str) -> tuple[list, dict, int]:
    """Both games of every seed. Returns for each seed how many places `one` was ahead
    and its share of the wins, how often each side looked and changed, and how many
    seeds the engine could not finish."""
    counts, standings, going, failed = {}, {}, {}, set()
    for seed in seeds:
        mine = set(random.Random(seed).sample(range(SEATS), SEATS // 2))
        for swap in (False, True):
            sides = [one if (n in mine) != swap else other for n in range(SEATS)]
            going[seed, swap] = _game(seed, sides, counts), sides
    answers = dict.fromkeys(going)
    while going:
        asked = {}
        for key, (game, sides) in list(going.items()):
            try:
                asked[key] = game.send(answers[key])
            except StopIteration as end:
                standings[key] = [sides[seat] == one for seat in end.value]
                del going[key]
            except RuntimeError:  # of the engine, about a rule it does not manage
                failed.add(key[0])
                del going[key]
        if asked:
            values = _judge.values([seen for part in asked.values() for seen in part])
            ends = np.cumsum([len(part) for part in asked.values()])[:-1]
            answers = dict(zip(asked, np.split(values, ends), strict=True))
    found = []
    for seed in seeds:
        if seed not in failed:
            both = np.array([standings[seed, swap] for swap in (False, True)])
            places = np.arange(1, SEATS + 1)
            ahead = [places[~row].mean() - places[row].mean() for row in both]
            found.append((float(np.mean(ahead)), float(both[:, 0].mean())))
    return found, counts, len(failed)


def duel(
    one: str,
    other: str,
    games: int,
    cards: str | Path,
    network: str | Path,
    device: str = "cpu",
    workers: int = 8,
    first: int = 0,
) -> Iterator[dict]:
    """Tells after every job how far `one` is ahead so far."""
    if one == other or not {one, other} <= set(SIDES):
        raise ValueError(f"two different sides of {', '.join(SIDES)}")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    needed = network if "network" in (one, other) else None
    seeds = range(first, first + max(1, games // 2))
    size = min(AT_ONCE, -(-len(seeds) // workers))
    jobs = [seeds[n : n + size] for n in range(0, len(seeds), size)]
    found, counts, failed = [], {}, 0
    with ProcessPoolExecutor(
        min(workers, len(jobs)), multiprocessing.get_context("spawn"),
        prepare, (cards, needed, device),
    ) as pool:  # fmt: skip
        for job in as_completed([pool.submit(play, part, one, other) for part in jobs]):
            part, looks, bad = job.result()
            found, failed = found + part, failed + bad
            for side, (looked, changed) in looks.items():
                before = counts.get(side, (0, 0))
                counts[side] = before[0] + looked, before[1] + changed
            if len(found) < 2:
                continue
            ahead, wins = np.array(found).T
            yield {
                "games": 2 * len(found),
                "places ahead": round(float(ahead.mean()), 3),
                "margin": round(float(1.96 * ahead.std(ddof=1) / len(ahead) ** 0.5), 3),
                "wins": round(float(wins.mean()), 3),
                "changed": {side: b / a for side, (a, b) in sorted(counts.items())},
                "failed": failed,
            }
