"""Does one way to play beat another?

    for now in duel("network", "critic", 400, "data/cards.json", networks, "cuda:0"):
        print(now)

Four seats play one way and four the other: see SIDES in self_play.py. Every game is
played twice with the seats swapped, so that both sides get the same heroes. Needs numpy,
and torch for the networks. See docs/value.md.
"""

import multiprocessing
import os
import random
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import self_play
from .self_play import BETA, SEATS, SIDES, TRIES, Match

NEEDS = {"network": "network", "player": "player", "searcher": "player"}
AT_ONCE = 8  # pairs of games in one job, which ask the network together


def play(seeds: Sequence[int], one: str, other: str) -> tuple[list, dict, int]:
    """Both games of every seed. Returns for each seed how many places `one` was ahead
    and its share of the wins, how often each side looked and changed, and how many
    seeds the engine could not finish."""
    pairs = []
    for seed in seeds:
        mine = set(random.Random(seed).sample(range(SEATS), SEATS // 2))
        sides = [one if n in mine else other for n in range(SEATS)]
        swapped = [other if n in mine else one for n in range(SEATS)]
        pairs.append((Match(seed, sides), Match(seed, swapped)))
    self_play.play([match for pair in pairs for match in pair])
    found, counts = [], {}
    for pair in pairs:
        for match in pair:
            for side, looked in match.looked.items():
                before = counts.get(side, (0, 0))
                counts[side] = before[0] + looked, before[1] + match.changed[side]
        if all(match.standing for match in pair):
            ahead = []
            for match in pair:
                mine = np.array(match.sides) == one
                ahead.append(match.places[~mine].mean() - match.places[mine].mean())
            wins = [match.sides[match.standing[0]] == one for match in pair]
            found.append((float(np.mean(ahead)), float(np.mean(wins))))
    return found, counts, len(pairs) - len(found)


def duel(
    one: str,
    other: str,
    games: int,
    cards: str | Path,
    networks: dict[str, str | Path],
    device: str = "cpu",
    workers: int = 8,
    first: int = 0,
    tries: int = TRIES,
    beta: float = BETA,
) -> Iterator[dict]:
    """Tells after every job how far `one` is ahead so far. `networks` has files for
    "network" and "player"; those that nobody needs are not read. A searcher tries each
    option in `tries` worlds, and `beta` is how much a better value counts."""
    if tries < 1 or beta < 0:
        raise ValueError("a search needs at least one world, and a beta of 0 or more")
    if one == other or not {one, other} <= set(SIDES):
        raise ValueError(f"two different sides of {', '.join(SIDES)}")
    needed = {NEEDS[side] for side in (one, other) if side in NEEDS}
    networks = {name: networks[name] for name in sorted(needed)}
    for path in networks.values():
        if not Path(path).exists():
            raise FileNotFoundError(f"there is no {path}")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    seeds = range(first, first + max(1, games // 2))
    size = min(AT_ONCE, -(-len(seeds) // workers))
    jobs = [seeds[n : n + size] for n in range(0, len(seeds), size)]
    found, counts, failed = [], {}, 0
    with ProcessPoolExecutor(
        min(workers, len(jobs)), multiprocessing.get_context("spawn"),
        self_play.prepare, (cards, networks, device, tries, beta),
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
            now = {
                "games": 2 * len(found),
                "places ahead": round(float(ahead.mean()), 3),
                "margin": round(float(1.96 * ahead.std(ddof=1) / len(ahead) ** 0.5), 3),
                "wins": round(float(wins.mean()), 3),
                "failed": failed,
            }
            if counts:
                shares = {side: b / a for side, (a, b) in sorted(counts.items())}
                now["changed"] = shares
            yield now
