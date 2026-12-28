"""Teaches the large player: first to copy the trained one, then to choose as its own
search does.

    for now in train("copy", "data/cards.json", "data/player.pt", hours=1, ...):
        print(now)
    for now in train("improve", "data/cards.json", "data/player.pt", hours=8, ...):
        print(now)

Other processes play the games (self_play.py) and hand over decisions. While it improves,
they take over the newest player each time it is saved. See docs/player.md.
"""

import math
import multiprocessing
import os
import time
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import catalog, self_play
from .fast import Engine
from .player import Player
from .self_play import BETA, TRIES, Decisions, Match, best_kind
from .value import DECAY, WARM_UP, Judge, Size, explained

STAGES = "copy", "improve"
RATE = {"copy": 3e-4, "improve": 1e-4}
FIRST_SEED = {"copy": 1 << 33, "improve": 1 << 34}  # games for checks count from 0
KEEP = 0.2  # of the decisions of a copied game
CHECK_KEEP = 0.05
CAST = ("searcher",) * 5 + ("player",) + ("trained",) * 2
BATCH = 1024
POOL = 16  # batches that are shuffled together
GAMES = 8  # in one job
REUSE = {"copy": 1, "improve": 3}  # how often each decision is learned from
LATER = 48  # jobs, before it comes again
REPORT = 300  # seconds, at most, until it is saved and the games go on with it

_file = None  # in each process that plays: the player's, and which version


def prepare(cards, networks: dict, device: str, tries: int, beta: float) -> None:
    global _file
    self_play.prepare(cards, networks, device, tries, beta)
    path = networks.get("player")
    _file = [path, _version(path), device] if path else None


def _version(path) -> int:
    return os.stat(path).st_mtime_ns


def copying(seeds: Sequence[int], keep: float):
    return self_play.copying(seeds, keep)


def improving(seeds: Sequence[int], cast: Sequence[str]):
    """With the newest player."""
    path, known, device = _file
    if (now := _version(path)) != known:
        engine = self_play._mind.engine
        self_play._nets["player"] = Player.load(path, engine, device)
        _file[1] = now
    return self_play.improving(seeds, cast)


class Players:
    """New decisions without end, well shuffled."""

    def __init__(
        self, stage: str, cards, path, workers: int, devices: Sequence[str], first: int,
        tries: int = TRIES, beta: float = BETA,
    ):  # fmt: skip
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(name, "1")
        self.stage, self.workers, self.next = stage, workers, first
        networks = {"player": path} if stage == "improve" else {}
        devices = list(devices)[:workers]
        context = multiprocessing.get_context("spawn")
        self.pools = [
            ProcessPoolExecutor(
                workers // len(devices) + (n < workers % len(devices)), context,
                prepare, (cards, networks, device, tries, beta),
            )
            for n, device in enumerate(devices)
        ]  # fmt: skip
        self.sent, self.waited, self.failed = 0, 0.0, 0
        self.matches: list[Match] = []  # since the last report

    def __enter__(self) -> "Players":
        return self

    def __exit__(self, *_) -> None:
        for pool in self.pools:
            pool.shutdown(cancel_futures=True)

    def for_checks(self, games: int) -> Decisions:
        jobs = [
            self.pools[n % len(self.pools)].submit(
                copying, range(n, min(n + GAMES, games)), CHECK_KEEP
            )
            for n in range(0, games, GAMES)
        ]
        return Decisions.joined([part for job in jobs if (part := job.result()[0])])

    def _send(self):
        pool = self.pools[self.sent % len(self.pools)]
        seeds = range(self.next, self.next + GAMES)
        self.next += GAMES
        self.sent += 1
        if self.stage == "copy":
            return pool.submit(copying, seeds, KEEP)
        return pool.submit(improving, seeds, CAST)

    def batches(self, size: int, pool: int) -> Iterator[Decisions]:
        jobs, waiting, again = deque(), [], deque()
        rng, arrived = np.random.default_rng(self.next), 0
        while True:
            while sum(map(len, waiting)) < 2 * pool:
                # One more for each process, so that none has to wait.
                while len(jobs) < 2 * self.workers:
                    jobs.append(self._send())
                before = time.monotonic()
                found, matches = jobs.popleft().result()
                self.waited += time.monotonic() - before
                self.failed += sum(not match.standing for match in matches)
                self.matches += matches
                if found is None:
                    if self.failed > max(100, 8 * arrived):
                        raise RuntimeError("the engine cannot finish these games")
                    continue
                arrived += 1
                waiting.append(found)
                for turn in range(1, REUSE[self.stage]):
                    again.append((arrived + turn * LATER, found))
                # Not in order when a decision comes more than twice.
                due = [part for when, part in again if when <= arrived]
                again = deque(one for one in again if one[0] > arrived)
                waiting += due
            # Half of them go, the others are shuffled again with what comes next.
            decisions = Decisions.joined(waiting)
            order = rng.permutation(len(decisions))
            cut = len(order) // 2 // size * size
            for start in range(0, cut, size):
                yield decisions.take(order[start : start + size])
            waiting = [decisions.take(order[cut:])]


# How good it is


def agrees(player: Player, decisions: Decisions) -> float:
    """How often it would choose what is to be learned."""
    ends = np.cumsum(decisions.counts)[:-1]
    rows = np.split(decisions.options, ends)
    wanted = np.split(decisions.chances, ends)
    same = [
        best_kind(options, one) == best_kind(options, other)
        for options, one, other in zip(rows, wanted, player.decide(decisions), strict=True)
    ]
    return float(np.mean(same))


def ahead(matches: Sequence[Match], side: str, other: str) -> tuple[float, float] | None:
    """How many places better one side ends than the other in the same games, and how far
    chance may have moved that."""
    found = []
    for match in matches:
        if match.standing:
            sides, places = np.array(match.sides), match.places
            found.append(places[sides == other].mean() - places[sides == side].mean())
    if len(found) < 2:
        return None
    return float(np.mean(found)), float(1.96 * np.std(found, ddof=1) / len(found) ** 0.5)


def _start(path: Path, start: str | Path | None, engine, size, device) -> Player:
    if path.exists():
        return Player.load(path, engine, device)
    if start:
        player = Player.after(Judge.load(start, engine), engine, device)
    else:
        player = Player.new(engine, size, device)
    player.about = {"stage": None, "steps": 0, "games": 0, "seconds": 0.0}
    return player


def train(
    stage: str,
    cards: str | Path,
    path: str | Path,
    hours: float,
    workers: int,
    device: str = "cpu",
    actors: Sequence[str] = (),
    start: str | Path | None = None,
    size: Size = Size(),
    batch: int = BATCH,
    pool: int | None = None,
    check_games: int = 400,
    report: float = REPORT,
    tries: int = TRIES,
    beta: float = BETA,
) -> Iterator[dict]:
    """Learn until this stage has taken so long in all, and go on from the file if there
    is one. A new player starts with the value network of `start`, if given. The games
    are played on `actors`, or else on `device`. To improve, the search tries each option
    in `tries` worlds, and `beta` is how much a better value counts. Both may change when
    it goes on."""
    self_play.check_search(tries, beta)
    if stage not in STAGES:
        raise ValueError(f"the stages are {' and '.join(STAGES)}")
    path, engine = Path(path), Engine(catalog.load(cards))
    if stage == "improve" and not path.exists():
        raise ValueError(f"there is no {path} yet: let it copy first")
    player = _start(path, start, engine, size, device)
    about = player.about
    if about["stage"] != stage:
        if about["stage"] == "improve":
            raise ValueError("this player is past copying")
        about |= {"stage": stage, "steps": 0, "games": 0, "seconds": 0.0}
        player.steps = None
    whole = hours * 3600
    steps = torch.optim.AdamW(player.network.parameters(), 1e-4, weight_decay=DECAY)
    if player.steps:
        steps.load_state_dict(player.steps)
    first = FIRST_SEED[stage] + about["games"]
    actors = actors or [device]
    with Players(stage, cards, path, workers, actors, first, tries, beta) as games:
        check = games.for_checks(check_games) if stage == "copy" else None
        if check:
            yield {"check decisions": len(check), **_checked(player, check)}
        report = min(report, whole / 10)
        before, already = time.monotonic(), about["seconds"]
        losses, began = [], before
        for decisions in games.batches(batch, pool or POOL * batch):
            if about["seconds"] >= whole:
                break
            gone = about["seconds"] / whole
            warm = min(1.0, (about["steps"] + 1) / WARM_UP)
            for group in steps.param_groups:
                slow = 0.02 + 0.49 * (1 + math.cos(math.pi * gone))
                group["lr"] = RATE[stage] * warm * slow
            losses.append(player.study(decisions, steps))
            about["steps"] += 1
            about["seconds"] = already + time.monotonic() - before
            if time.monotonic() - began < report and about["seconds"] < whole:
                continue
            about["games"] = games.next - FIRST_SEED[stage]
            player.steps = steps.state_dict()
            player.save(path)
            spent = time.monotonic() - began
            now = {
                "hours": round(about["seconds"] / 3600, 2), "steps": about["steps"],
                "games": about["games"], "failed": games.failed,
                "decisions a second": round(len(losses) * batch / spent),
                "waiting for games": round(games.waited / spent, 2),
            }  # fmt: skip
            for name in losses[0]:
                now[f"surprise, {name}"] = round(
                    float(np.mean([loss[name] for loss in losses])), 4
                )
            now |= _checked(player, check) if check else _played(games.matches)
            yield now
            # The time that checking takes does not count.
            moment = time.monotonic()
            before, already = moment, about["seconds"]
            losses, began = [], moment
            games.waited, games.matches = 0.0, []


def _checked(player: Player, check: Decisions) -> dict:
    values = player.values(check.positions)
    return {
        "agrees": round(agrees(player, check), 3),
        "explained": explained(values, check.positions),
    }


def _played(matches: Sequence[Match]) -> dict:
    """What the games to learn from say, with players as they were a while ago."""
    now = {}
    looked = sum(match.looked.get("searcher", 0) for match in matches)
    if looked:
        changed = sum(match.changed.get("searcher", 0) for match in matches)
        now["changed by search"] = round(changed / looked, 3)
    for side in ("searcher", "player"):
        if found := ahead(matches, side, "trained"):
            now[f"{side} ahead of trained"] = "{:.2f} +/- {:.2f}".format(*found)
    return now
