"""Teaches the large player: first to copy the trained one, then to choose as its own
search does. In between, it can mend how the player judges and leave how it plays.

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
from collections import Counter, deque
from collections.abc import Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import catalog, self_play
from .builds import BUILDS
from .fast import Engine
from .player import Player
from .self_play import BETA, LEARNING, TRIES, Decisions, Match, best_kind
from .specialist import BONUS, PULL, Special, fading, there
from .value import DECAY, WARM_UP, Judge, Size, explained, margin, surprises
from .value_games import LOOSE

STAGES = "copy", "repair", "improve"
RATE = {"copy": 3e-4, "repair": 2e-4, "improve": 1e-4}
# Games for checks count from 0, and judging.py from 4 << 33.
FIRST_SEED = {"copy": 1 << 33, "improve": 2 << 33, "repair": 3 << 33}
KEEP = 0.2  # of the decisions of a copied game
CHECK_KEEP = 0.05
# Two seats are for one that stays as it is, to see how the player gets ahead: the
# champion if there is one, and the trained player otherwise.
CAST = ("searcher",) * 5 + ("player",) + ("trained",) * 2
# How a game ends is one thing to learn for each player in it, however many decisions it
# has. So most of that comes from many quick games, in which nobody searches.
QUICK_CAST = ("player",) * 6 + ("trained",) * 2
# A specialist has to be good among players who play as always, not among its own kind.
SPECIAL_CAST = ("searcher",) * 3 + ("player",) + ("champion",) * 4
SPECIAL_QUICK_CAST = ("player",) * 4 + ("champion",) * 4
QUICK = 4  # quick jobs for each with a search
EACH = 8  # decisions of a player in a game that know how it ended
EACH_REPAIR = 16  # which has only quick games. Copying takes 20, and learns none by heart
HELD = 8  # one job of so many is kept out, to see how the player judges new games
BATCH = 1024
POOL = 16  # batches that are shuffled together
GAMES = 8  # in one job
# How often each choice is learned from. How a game ended is used once.
REUSE = {"copy": 1, "repair": 1, "improve": 3}
LATER = 100  # jobs, before it comes again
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


def improving(
    seeds: Sequence[int], cast: Sequence[str], each: int | None = EACH,
    themes: bool = False, special: Special | None = None,
):  # fmt: skip
    """With the newest player."""
    _renew()
    return self_play.improving(seeds, cast, each, themes, special)


def against(cast: Sequence[str], champion: bool) -> tuple[str, ...]:
    """The same players, with the champion for the trained one."""
    return tuple(
        "champion" if champion and side == "trained" else side for side in cast
    )


def quick(
    seeds: Sequence[int], loose: int, repair: bool, cast: Sequence[str] = QUICK_CAST,
    themes: bool = False, special: Special | None = None,
):  # fmt: skip
    """To mend how it judges, it goes on playing as it did at the start."""
    if not repair:
        _renew()
    each = EACH_REPAIR if repair else EACH
    return self_play.quick(seeds, cast, each, loose, themes, special)


def _renew() -> None:
    path, known, device = _file
    if (now := _version(path)) != known:
        engine = self_play._mind.engine
        self_play._nets["player"] = Player.load(path, engine, device)
        _file[1] = now


class Players:
    """New decisions without end, well shuffled."""

    def __init__(
        self, stage: str, cards, path, workers: int, devices: Sequence[str], first: int,
        tries: int = TRIES, beta: float = BETA, champion: str | Path | None = None,
        placer: str | Path | None = None, finisher: str | Path | None = None,
        themes: float = 0.0,
    ):  # fmt: skip
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(name, "1")
        self.stage, self.workers, self.next = stage, workers, first
        self.themes = themes
        self.special: Special | None = None  # the bonus may change while they play
        networks = {} if stage == "copy" else {"player": path}
        if champion:
            networks["champion"] = champion
        if placer:  # the same for both, so that only the shop makes a difference
            networks |= {"placer": placer, "champion placer": placer}
        if finisher:
            networks["finisher"] = finisher
        self.champion = champion is not None
        devices = list(devices)[:workers]
        count = len(devices)
        self.sizes = [workers // count + (n < workers % count) for n in range(count)]
        context = multiprocessing.get_context("spawn")
        self.pools = [
            ProcessPoolExecutor(
                size, context, prepare, (cards, networks, device, tries, beta)
            )
            for size, device in zip(self.sizes, devices, strict=True)
        ]
        self.jobs: dict = {}  # that are not back: their pool and kind
        self.sent, self.waited, self.failed = 0, 0.0, 0
        # Since the last report:
        self.matches: list[Match] = []
        self.themed: list[Match] = []  # in which someone may have got another board
        self.held: list[Decisions] = []  # never learned from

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

    def _kind(self) -> str:
        if self.stage == "copy":
            return "copied"
        turn = self.sent % (1 + QUICK) if self.stage == "improve" else 1 + self.sent % 2
        return "searched" if turn == 0 else "loose" if turn % 2 else "quick"

    def _with_themes(self) -> bool:
        """For whole turns of all kinds, spread evenly."""
        turn = self.sent // (1 + QUICK)
        return int((turn + 1) * self.themes) > int(turn * self.themes)

    def _send(self) -> None:
        """To where there is least to do, as a game with a search takes much longer."""
        busy = Counter(at for at, _ in self.jobs.values())
        at = min(range(len(self.pools)), key=lambda n: busy[n] / self.sizes[n])
        kind, pool, themes = self._kind(), self.pools[at], self._with_themes()
        seeds = range(self.next, self.next + GAMES)
        self.next += GAMES
        self.sent += 1
        if kind == "copied":
            job = pool.submit(copying, seeds, KEEP)
        elif kind == "searched":
            cast = SPECIAL_CAST if self.special else against(CAST, self.champion)
            job = pool.submit(improving, seeds, cast, EACH, themes, self.special)
        else:
            loose = LOOSE * (kind == "loose")
            cast = against(QUICK_CAST, self.champion)
            if self.special:
                cast = SPECIAL_QUICK_CAST
            repair = self.stage == "repair"
            job = pool.submit(quick, seeds, loose, repair, cast, themes, self.special)
        self.jobs[job] = at, kind

    def _back(self) -> tuple[Decisions | None, list[Match], str]:
        """The next that is ready."""
        # One more for each process, so that none has to wait.
        while len(self.jobs) < 2 * self.workers:
            self._send()
        before = time.monotonic()
        done, _ = wait(self.jobs, return_when=FIRST_COMPLETED)
        self.waited += time.monotonic() - before
        job = done.pop()
        _, kind = self.jobs.pop(job)
        return *job.result(), kind

    def _to_learn(self, found: Decisions, kind: str, number: int) -> Decisions | None:
        """What this job teaches. Of some, how the games ended is held back."""
        if kind == "copied":
            return found
        only_ends = self.stage == "improve" and kind != "searched"
        if only_ends:  # it did not search, so its choices are nothing new
            found = replace(found, chances=np.zeros_like(found.chances))
        if number % HELD:
            return found
        self.held.append(found.take(np.flatnonzero(found.positions.places)))
        return None if only_ends else found.ending(False)

    def batches(self, size: int, pool: int) -> Iterator[Decisions]:
        waiting, again = [], deque()
        rng, arrived, empty = np.random.default_rng(self.next), Counter(), 0
        while True:
            while sum(map(len, waiting)) < 2 * pool:
                found, matches, kind = self._back()
                self.failed += sum(not match.standing for match in matches)
                # Luck, or a gift, says less about who is better.
                self.themed += [match for match in matches if match.gifts]
                if kind != "loose":
                    self.matches += [match for match in matches if not match.gifts]
                if found is None:
                    empty += 1
                    if empty > 20 + arrived.total():
                        raise RuntimeError("these games teach nothing, or do not finish")
                    continue
                found = self._to_learn(found, kind, arrived[kind])
                arrived[kind] += 1
                now = arrived.total()
                if found is None:
                    continue
                waiting.append(found)
                if kind == "searched":
                    for turn in range(1, REUSE[self.stage]):
                        again.append((now + turn * LATER, found.ending(False)))
                # Not in order when a decision comes more than twice.
                due = [part for when, part in again if when <= now]
                again = deque(one for one in again if one[0] > now)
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
    wanted, chosen = np.split(decisions.chances, ends), player.decide(decisions)
    same = [
        best_kind(options, one) == best_kind(options, other)
        for options, one, other in zip(rows, wanted, chosen, strict=True)
    ]
    return float(np.mean(same))


def ahead(matches: Sequence[Match], side: str, other: str) -> tuple[float, float] | None:
    """How many places better one side ends than the other in the same games, and how far
    chance may have moved that."""
    found = []
    for match in matches:
        if match.standing and {side, other} <= set(match.sides):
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
    champion: str | Path | None = None,
    placer: str | Path | None = None,
    finisher: str | Path | None = None,
    themes: float = 0.0,
    build: str = "",
    bonus: float = BONUS,
) -> Iterator[dict]:
    """Learn until this stage has taken so long in all, and go on from the file if there
    is one. A new player starts with the value network of `start`, if given. The games
    are played on `actors`, or else on `device`. To improve, the search tries each option
    in `tries` worlds, and `beta` is how much a better value counts. Both may change when
    it goes on, and so may the `champion`: the file of another player, who takes two
    seats in every game instead of the trained one. `placer` is the file of a network
    that says where the characters of both stand, instead of the rules. In a share of
    `themes` of the games, some players get a board of themes.py on the way, or go for a
    build. With `build`, it becomes a specialist (specialist.py), against the champion, and
    `bonus` is how many places a board of the build counts for at first. The hours of that
    count from its start."""
    self_play.check_search(tries, beta)
    if stage not in STAGES:
        raise ValueError(f"the stages are {', '.join(STAGES)}")
    path, engine = Path(path), Engine(catalog.load(cards))
    if stage != "copy" and not path.exists():
        raise ValueError(f"there is no {path} yet: let it copy first")
    if (champion or placer) and stage == "copy":
        raise ValueError("a player that copies plays no games of its own")
    if finisher and stage != "improve":
        raise ValueError("only the search of improving finishes turns")
    if not 0 <= themes <= 1:
        raise ValueError("the share of games with themes is from 0 to 1")
    if themes and stage != "improve":
        raise ValueError("only improving has games with themes")
    if build:
        if stage != "improve" or not champion:
            raise ValueError("a specialist improves, and needs a champion to play against")
        if build not in BUILDS:
            raise ValueError(f"no such build: {build}. There are {', '.join(BUILDS)}")
        if not 0 <= bonus <= 7:
            raise ValueError("the bonus is from 0 to 7 places")
    for file in (placer, finisher):
        if file and not Path(file).exists():
            raise ValueError(f"there is no {file}")
    if champion:
        if not Path(champion).exists():
            raise ValueError(f"there is no {champion}")
        if Path(champion).resolve() == path.resolve():
            raise ValueError("the champion has to be another file, that stays as it is")
    player = _start(path, start, engine, size, device)
    about = player.about
    if about["stage"] != stage or about.get("build", "") != build:
        if stage == "copy" and about["stage"]:
            raise ValueError("this player is past copying")
        # So that it never sees the games of an earlier run of this stage again.
        about["earlier"] = about.get("earlier", 0) + about["games"]
        about |= {"stage": stage, "build": build, "steps": 0, "games": 0, "seconds": 0.0}
        player.steps = None
    whole = hours * 3600
    steps = torch.optim.AdamW(player.network.parameters(), 1e-4, weight_decay=DECAY)
    if player.steps:
        steps.load_state_dict(player.steps)
    first = FIRST_SEED[stage] + about.get("earlier", 0)
    next, actors = first + about["games"], actors or [device]
    players = Players(
        stage, cards, path, workers, actors, next, tries, beta, champion, placer,
        finisher, themes,
    )  # fmt: skip
    def left() -> Special | None:
        gone = about["seconds"] / whole
        return Special(build, fading(bonus, gone), fading(PULL, gone)) if build else None

    with players as games:
        games.special = left()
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
            games.special = left()
            if time.monotonic() - began < report and about["seconds"] < whole:
                continue
            about["games"] = games.next - first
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
                known = [loss[name] for loss in losses if not math.isnan(loss[name])]
                now[f"surprise, {name}"] = round(float(np.mean(known or math.nan)), 4)
            if check:
                now |= _checked(player, check)
            else:
                if games.held:
                    now |= _new(player, Decisions.joined(games.held), stage)
                now |= _played(games.matches) | _given(games.themed)
                if build:
                    now["bonus"] = round(games.special.bonus, 2)
                    now |= _specialised(games.matches, build)
            yield now
            # The time that checking takes does not count.
            moment = time.monotonic()
            before, already = moment, about["seconds"]
            losses, began = [], moment
            games.waited, games.matches, games.held = 0.0, [], []
            games.themed = []


def _checked(player: Player, check: Decisions) -> dict:
    values = player.values(check.positions)
    return {
        "agrees": round(agrees(player, check), 3),
        "explained": explained(values, check.positions),
    }


def _new(player: Player, held: Decisions, stage: str) -> dict:
    """How it judges games that it did not learn from, and never will."""
    positions = held.positions
    losses = surprises(player.chances(positions), positions)
    now = {
        "surprise, new games": f"{losses.mean():.4f} +/- "
        f"{margin(losses, positions.games):.3f}",
        "explained": explained(player.values(positions), positions),
    }
    if stage == "repair":  # it should still play as it did
        now["agrees"] = round(agrees(player, held), 3)
    return now


def _given(matches: Sequence[Match]) -> dict:
    """In which place they ended on average who got a part of a board, or a whole one, or
    went for a build by themselves, for each theme."""
    places: dict[str, dict[str, list[int]]] = {
        "places with themes": {}, "places with whole boards": {},
        "places going for a build": {},
    }  # fmt: skip
    parts, wholes, going = places.values()
    for match in matches:
        if not match.standing:
            continue
        found = [
            (wholes if gift.whole else parts, gift.name, seat)
            for seat, gift in match.given.items()
        ]
        found += [
            (going, match.builds[seat].name, seat)
            for seat in match.committed if seat not in match.given
        ]
        for some, name, seat in found:
            some.setdefault(name, []).append(int(match.places[seat]))
    return {
        kind: " ".join(f"{name} {np.mean(some[name]):.1f}" for name in sorted(some))
        + f" ({sum(map(len, some.values()))})"
        for kind, some in places.items() if some
    }  # fmt: skip


def _specialised(matches: Sequence[Match], build: str) -> dict:
    """How often the last board was one of the build, how those games ended, and how many
    cards of the build the last boards had on average. Who gets
    that far has lasted a while, so the champion is there to compare."""
    now = {}
    for name, sides in ("its", LEARNING), ("champion's", ("champion",)):
        ends: dict[bool, list[int]] = {True: [], False: []}
        cards = []
        for match in matches:
            if match.standing:
                for seat, made in match.built.items():
                    if match.sides[seat] in sides:
                        ends[there(made)].append(int(match.places[seat]))
                        cards.append(made[0])
        if count := sum(map(len, ends.values())):
            told = f"{len(ends[True]) / count:.3f}"
            for some, when in (ends[True], "place"), (ends[False], "others"):
                if some:
                    told += f" {when} {np.mean(some):.2f}"
            now[f"{name} {build}"] = f"{told} cards {np.mean(cards):.2f}"
    return now


def _played(matches: Sequence[Match]) -> dict:
    """What the games to learn from say, with players as they were a while ago."""
    now = {}
    looked = sum(match.looked.get("searcher", 0) for match in matches)
    if looked:
        changed = sum(match.changed.get("searcher", 0) for match in matches)
        now["changed by search"] = round(changed / looked, 3)
    pairs = [
        (side, still) for still in ("champion", "trained") for side in ("searcher", "player")
    ]
    pairs.append(("searcher", "player"))
    for side, other in pairs:
        if found := ahead(matches, side, other):
            now[f"{side} ahead of {other}"] = "{:.2f} +/- {:.2f}".format(*found)
    return now
