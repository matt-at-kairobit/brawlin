"""Teaches the network that places characters, with boards of any player.

    for now in train("data/cards.json", "data/placer.pt", hours=1, workers=8,
                     side="player", player="data/player.pt", device="cuda:0"):
        print(now)

Other processes play games, let the boards fight in many arrangements (placing.py) and hand
over what those were worth. Half of the arrangements are what the network itself likes
best, so that it finds out where it is wrong. See docs/placing.md.
"""

import math
import multiprocessing
import os
import time
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import torch

from . import catalog, placing, self_play
from .fast import Engine
from .fast_shop import FastShop
from .placing import TRIES, Lessons
from .placing_net import SMALL, Placer
from .self_play import SEATS, Match
from .value import Size

SIDES = "trained", "player"
LOOSE = 100  # choices of a thousand, in every other job
PROPOSED = TRIES // 2
RATE = 1e-3
WARM_UP = 200  # steps
BATCH = 256
USES = 10  # of each lesson, on average
MOST = 200_000  # lessons to keep
HELD = 10  # one job of so many is only for checks
CHECKS = 4_000  # lessons
REPORT = 300  # seconds
FIRST_SEED = 5 << 33  # no other training uses these games

_file = None  # in each process: the network's, which version, and the device


def prepare(cards, networks: dict, path: Path, device: str) -> None:
    global _file
    self_play.prepare(cards, networks, device)
    _file = [path, None, device]


def _renew() -> None:
    path, known, device = _file
    if path.exists() and (now := os.stat(path).st_mtime_ns) != known:
        engine = self_play._mind.engine
        self_play._nets["placer"] = Placer.load(path, engine, device)
        _file[1] = now


def lessons(seed: int, side: str) -> tuple[Lessons | None, int]:
    """From some games at once, and how many the engine could not finish. The players
    stand where the newest network says, if they can have one."""
    _renew()
    engine, rng = self_play._mind.engine, np.random.default_rng([seed, 1])
    rounds: dict[int, list[FastShop]] = {}

    def watch(match: Match, round: int, shop: FastShop) -> None:
        rounds.setdefault(round, []).append(FastShop(engine, numbers=shop.state()))

    matches = [Match(seed + n, [side] * SEATS) for n in range(placing.TABLES)]
    loose = LOOSE * (seed // placing.TABLES % 2)
    self_play.play(matches, loose=loose, watch=watch)
    placer, propose = self_play._nets.get("placer"), None
    if placer:
        def propose(player, things):
            return placer.ranked(player, things, PROPOSED)

    kept = [one for shops in rounds.values() for one in placing.taught(shops, rng, propose)]
    return Lessons.of(kept), sum(not match.standing for match in matches)


def checked(placer: Placer, held: Lessons) -> dict:
    """How well it knows what arrangements of new boards are worth, and what its favourite
    of those tried gains over how they stood."""
    placer.network.eval()
    parts = np.array_split(np.arange(len(held)), -(-len(held) // BATCH))
    with torch.inference_mode():
        scores = [placer.scores(held.take(part)).cpu().numpy() for part in parts]
    scores, worth = np.concatenate(scores), held.worth
    off = scores - scores.mean(1, keepdims=True) - worth + worth.mean(1, keepdims=True)
    gain = worth[np.arange(len(worth)), scores.argmax(1)] - worth[:, 0]
    return {
        "explained": round(float(1 - (off**2).mean() / worth.var(axis=1).mean()), 3),
        "better than they stood": f"{gain.mean():+.3f} +/- "
        f"{1.96 * gain.std() / len(gain) ** 0.5:.3f}",
    }


def train(
    cards: str | Path,
    path: str | Path,
    hours: float,
    workers: int,
    side: str = "player",
    player: str | Path | None = None,
    device: str = "cpu",
    size: Size = SMALL,
    report: float = REPORT,
    batch: int = BATCH,
) -> Iterator[dict]:
    """Learn until it has taken so long in all, and go on from the file if there is one.
    The boards are those of the `player` in this file, or of the trained one."""
    if side not in SIDES:
        raise ValueError(f"the boards are of {' or '.join(SIDES)}")
    networks = self_play.needed([side], {"player": player})
    path, engine = Path(path), Engine(catalog.load(cards))
    exists = path.exists()
    placer = Placer.load(path, engine, device) if exists else Placer.new(engine, size, device)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    about, whole = placer.about, hours * 3600
    steps = torch.optim.AdamW(placer.network.parameters(), RATE, weight_decay=0.01)
    rng = np.random.default_rng(about["steps"])
    # New games each time, whatever became of the last run.
    next = FIRST_SEED + int(about.setdefault("seeds", 0))
    known: list[Lessons] = []
    held: list[Lessons] = []
    learned = arrived = failed = came = told = 0
    joined, losses, fresh = None, [], 0
    jobs = set()
    with ProcessPoolExecutor(
        workers, multiprocessing.get_context("spawn"), prepare,
        (cards, networks, path, device),
    ) as pool:  # fmt: skip
        try:
            before, already = time.monotonic(), about["seconds"]
            began = before
            first_steps = about["steps"]
            while about["seconds"] < whole:
                while len(jobs) < 2 * workers:
                    jobs.add(pool.submit(lessons, next, side))
                    next += placing.TABLES
                enough = came * USES > learned
                timeout = 0 if joined and enough else None
                done, jobs = wait(jobs, timeout, return_when=FIRST_COMPLETED)
                for job in done:
                    found, bad = job.result()
                    failed += bad
                    arrived += 1
                    if found is None:
                        if failed > 20 and not came:
                            raise RuntimeError("the engine does not finish these games")
                        continue
                    if arrived % HELD == 1 or not held:
                        held.append(found)
                        while sum(map(len, held)) - len(held[0]) > CHECKS:
                            held.pop(0)
                    else:
                        known.append(found)
                        came += len(found)
                        fresh += len(found)
                # Joining costs time, so not for every job.
                have = len(joined) if joined else 0
                if fresh >= max(batch, have // 20):
                    if not joined:  # waiting for the first ones does not count
                        before = began = time.monotonic()
                    joined = Lessons.joined(known)
                    joined = joined.take(slice(-MOST, None))
                    known, fresh = [joined], 0
                if joined and came * USES > learned:
                    gone = min(1.0, about["seconds"] / whole)
                    warm = min(1.0, (about["steps"] - first_steps + 1) / WARM_UP)
                    slow = max(0.02, 0.5 * (1 + math.cos(math.pi * gone)))
                    for group in steps.param_groups:
                        group["lr"] = RATE * warm * slow
                    part = joined.take(rng.integers(len(joined), size=batch))
                    losses.append(placer.learn(part, steps))
                    learned += batch
                    about["steps"] += 1
                now = time.monotonic()
                if joined:
                    about["seconds"] = already + now - before
                if losses and held and (
                    now - began > min(report, whole / 10) or about["seconds"] >= whole
                ):  # fmt: skip
                    began = now
                    about["boards"] += came - told
                    told, about["seeds"] = came, next - FIRST_SEED
                    placer.save(path)
                    yield {
                        "hours": round(about["seconds"] / 3600, 2),
                        "steps": about["steps"], "boards": about["boards"],
                        "failed": failed, "off": round(float(np.mean(losses)), 4),
                        **checked(placer, Lessons.joined(held)),
                    }  # fmt: skip
                    losses = []
        finally:
            pool.shutdown(cancel_futures=True)
