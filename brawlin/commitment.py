"""How far does a player get who goes for one build from the start?

    for now in measure([Build("dwarves"), Build("treants")], 200, "data/cards.json", networks):
        print(now)

One seat of every game is committed to a build (builds.py), against seven players who are
not. The same game is also played with nobody committed, and the difference for that seat
is what the build gains or costs. The network has never learned to play these builds, so
this says how good they are in its hands. See docs/player.md.
"""

import multiprocessing
import os
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import self_play
from .builds import BUILDS, Build
from .self_play import SEATS, Match

AT_ONCE = 4  # games of each build in one job


def play(seeds: Sequence[int], builds: Sequence[Build], side: str) -> list[tuple]:
    """For each seed: the place of a seat without a build and with each, and what its
    last board was made of. None if the engine could not finish one of the games."""
    games = []
    for seed in seeds:
        seat = seed % SEATS
        plain = Match(seed, [side] * SEATS)
        games.append(
            [plain, *(Match(seed, plain.sides, builds={seat: one}) for one in builds)]
        )
    self_play.play([match for same in games for match in same])
    found = []
    for seed, same in zip(seeds, games, strict=True):
        if not all(match.standing for match in same):
            found.append(None)
            continue
        seat = seed % SEATS
        places = [int(match.places[seat]) for match in same]
        made = [
            (*match.built.get(seat, (0, 0, 0)), match.committed.get(seat, 0))
            for match in same[1:]
        ]
        found.append((places, made))
    return found


def measure(
    builds: Sequence[Build],
    games: int,
    cards: str | Path,
    networks: dict[str, str | Path],
    side: str = "player",
    device: str = "cpu",
    workers: int = 8,
    first: int = 0,
) -> Iterator[list[dict]]:
    """Tells after every job how each build does so far, in `games` games for each."""
    if unknown := {build.name for build in builds} - set(BUILDS):
        raise ValueError(f"no such build: {', '.join(sorted(unknown))}")
    networks = self_play.needed((side,), networks)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    seeds = range(first, first + games)
    size = max(1, min(AT_ONCE, -(-games // workers)))
    jobs = [seeds[n : n + size] for n in range(0, games, size)]
    found, failed = [], 0
    with ProcessPoolExecutor(
        max(1, min(workers, len(jobs))), multiprocessing.get_context("spawn"),
        self_play.prepare, (cards, networks, device),
    ) as pool:  # fmt: skip
        for job in as_completed([pool.submit(play, part, builds, side) for part in jobs]):
            part = job.result()
            failed += part.count(None)
            found += [one for one in part if one]
            if len(found) > 1:
                yield summary(builds, found, failed)


def _margin(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    return float(1.96 * values.std(ddof=1) / len(values) ** 0.5)


def summary(builds: Sequence[Build], found: Sequence[tuple], failed: int) -> list[dict]:
    places = np.array([places for places, _ in found], float)
    told = []
    for n, build in enumerate(builds):
        gained = places[:, 0] - places[:, n + 1]
        ours, all, about, since = np.array([made[n] for _, made in found], float).T
        went = since > 0  # in the other games nothing was different
        told.append({
            "build": build.name,
            "when": "key card seen" if build.seen else f"from round {build.since}",
            "games": len(found),
            "place": round(float(places[:, n + 1].mean()), 2),
            "gained": round(float(gained.mean()), 2),
            "margin": round(_margin(gained), 2),
            "wins": round(float((places[:, n + 1] == 1).mean()), 3),
            "went for it": round(float(went.mean()), 2),
            "gained then": round(float(gained[went].mean()), 2) if went.any() else 0.0,
            "margin then": round(_margin(gained[went]), 2),
            "of the build": round(float(ours[went].sum() / max(all[went].sum(), 1)), 2),
            "had its key card": round(float((about[went] > 0).mean()), 2)
            if went.any() else 0.0,
            "failed": failed,
        })  # fmt: skip
    return told


def report(told: Sequence[dict]) -> Iterator[str]:
    """A table, the best first."""
    yield (
        f"{'build':10}{'goes for it':17}{'place':>6}{'gained':>15}{'won':>6}"
        f"{'did':>6}{'gained then':>16}{'its cards':>11}{'key card':>10}"
    )
    for one in sorted(told, key=lambda one: -one["gained"]):
        yield (
            f"{one['build']:10}{one['when']:17}{one['place']:6.2f}"
            f"{one['gained']:+8.2f} ± {one['margin']:.2f}{one['wins']:6.0%}"
            f"{one['went for it']:6.0%}"
            f"{one['gained then']:+9.2f} ± {one['margin then']:.2f}"
            f"{one['of the build']:11.0%}{one['had its key card']:10.0%}"
        )
    if told and told[0]["failed"]:
        yield f"{told[0]['failed']} games could not be finished"
