"""A small, fast copy of the large player, to finish the turns inside a search.

    for now in train("data/cards.json", "data/finisher.npz", hours=0.5, workers=8,
                     player="data/player.pt", device="cuda:0"):
        print(now)

The large player plays for everyone and says how likely it finds each option. A network of
the kind that the compiled engine can ask (learned.py) learns to say the same. It sees less
than the large one, but needs no GPU, and a search asks it hundreds of times for every
decision. See docs/player.md. Training needs torch, using it does not.
"""

import math
import multiprocessing
import os
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import self_play
from .learned import BAGS, KINDS, NOTHING, TRAINED, Model, Network, View, shipped
from .self_play import SEATS, Match

GAMES = 8  # in one job
LOOSE = 100  # choices of a thousand, in every other job
KEEP = 0.5  # of the decisions, as those of a turn are much alike
RATE = 2e-3
WARM_UP = 300  # steps
BATCH = 1024
USES = 4  # of each decision, on average
MOST = 1_500_000  # decisions to keep
HELD = 10  # one job of so many is only for checks
CHECKS = 20_000  # decisions
REPORT = 120  # seconds
FIRST_SEED = 6 << 33  # no other training uses these games


@dataclass(frozen=True)
class Size:
    """Numbers for each card, and the widths of the layers."""

    embedding: int = 24
    first: int = 128
    second: int = 32


@dataclass(frozen=True)
class Views:
    """Many decisions as the small network sees them, and the chances to learn."""

    state: np.ndarray
    bags: np.ndarray  # decision, bag, card; filled up with NOTHING
    options: np.ndarray  # the rows of all, one decision after the other
    cards: np.ndarray
    targets: np.ndarray
    chances: np.ndarray
    counts: np.ndarray  # of the options of each

    def __len__(self) -> int:
        return len(self.counts)

    @classmethod
    def of(cls, seen: Sequence[tuple[View, np.ndarray]]) -> "Views":
        views = [view for view, _ in seen]
        long = max(len(bag) for view in views for bag in view.bags)
        bags = np.full((len(views), len(BAGS), max(long, 1)), NOTHING, np.int16)
        for row, view in zip(bags, views, strict=True):
            for places, bag in zip(row, view.bags, strict=True):
                places[: len(bag)] = bag
        return cls(
            np.stack([view.state for view in views]).astype(np.float32),
            bags,
            np.concatenate([view.options for view in views]).astype(np.float16),
            np.concatenate([view.cards for view in views]).astype(np.int16),
            np.concatenate([view.targets for view in views]).astype(np.int16),
            np.concatenate([chances for _, chances in seen]).astype(np.float32),
            np.array([len(view.cards) for view in views]),
        )

    @classmethod
    def joined(cls, parts: Sequence["Views"]) -> "Views":
        long = max(part.bags.shape[2] for part in parts)
        bags = [
            np.pad(part.bags, ((0, 0), (0, 0), (0, long - part.bags.shape[2])),
                   constant_values=NOTHING)
            for part in parts
        ]  # fmt: skip

        def all(name: str) -> np.ndarray:
            return np.concatenate([getattr(part, name) for part in parts])

        rest = map(all, ("options", "cards", "targets", "chances", "counts"))
        return cls(all("state"), np.concatenate(bags), *rest)

    def take(self, chosen: np.ndarray) -> "Views":
        counts = self.counts[chosen]
        starts = (np.cumsum(self.counts) - self.counts)[chosen]
        within = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        rows = np.repeat(starts, counts) + within
        return Views(
            self.state[chosen], self.bags[chosen], self.options[rows], self.cards[rows],
            self.targets[rows], self.chances[rows], counts,
        )  # fmt: skip


# What to learn from: this runs in other processes


def lessons(seed: int, keep: float = KEEP) -> tuple[Views | None, int]:
    """What the player would do in some new games, and how many of those the engine could
    not finish."""
    rng, seen = np.random.default_rng([seed, 2]), []

    def heard(turn, shop, chances) -> None:
        if rng.random() < keep:
            seen.append((turn.think(shop).view, np.asarray(chances, np.float32)))

    matches = [Match(seed + n, ["player"] * SEATS) for n in range(GAMES)]
    loose = LOOSE * (seed // GAMES % 2)
    self_play.play(matches, loose=loose, heard=heard)
    failed = sum(not match.standing for match in matches)
    return Views.of(seen) if seen else None, failed


# Learning


def best(views: Views, chances: np.ndarray) -> np.ndarray:
    """The row that would be played in each decision, as `favourite` in learned.py."""
    kinds = views.options[:, : len(KINDS)].argmax(1)
    of = np.repeat(np.arange(len(views)), views.counts)
    sums = np.zeros((len(views), len(KINDS)))
    np.add.at(sums, (of, kinds), chances)
    score = np.where(kinds == sums.argmax(1)[of], chances, -1.0)
    starts = np.cumsum(views.counts) - views.counts
    order = np.lexsort((np.arange(len(of)), -score, of))
    return order[starts]


def agrees(views: Views, chances: np.ndarray) -> float:
    """How often it would play the same as the one to learn from."""
    return float((best(views, chances) == best(views, views.chances)).mean())


class Pupil:
    """The network of learned.py in torch, to train it."""

    def __init__(self, weights: dict[str, np.ndarray], device: str = "cpu"):
        import torch

        self.torch, self.device = torch, device
        self.weights = {
            name: torch.tensor(table, device=device, requires_grad=True)
            for name, table in weights.items()
        }

    @classmethod
    def new(cls, size: Size, device: str = "cpu") -> "Pupil":
        old = shipped(TRAINED).network.weights
        state = len(old["state"]) - len(BAGS) * old["cards"].shape[1]
        option, cards = len(old["direct"]), len(old["cards"])
        rng = np.random.default_rng(0)

        def table(rows: int, columns: int, size: float) -> np.ndarray:
            return rng.normal(0, size, (rows, columns)).astype(np.float32)

        wide_state = state + len(BAGS) * size.embedding
        wide_option = option + 3 * size.embedding
        return cls({
            "cards": table(cards, size.embedding, 0.1),
            "state": table(wide_state, size.first, wide_state**-0.5),
            "option": table(wide_option, size.first, wide_option**-0.5),
            "second": table(size.first, size.second, size.first**-0.5),
            "second bias": np.zeros(size.second, np.float32),
            "score": table(size.second, 1, 0.01),
            "direct": np.zeros((option, 1), np.float32),
        }, device)  # fmt: skip

    def network(self) -> Network:
        weights = {
            name: table.detach().cpu().numpy().copy()
            for name, table in self.weights.items()
        }
        weights["cards"][NOTHING] = 0
        return Network(weights)

    def logs(self, views: Views):
        """The logarithm of the chance of every option, and the decision each is of."""
        torch, w = self.torch, self.weights

        def there(row, kind=torch.long):
            return torch.from_numpy(row).to(self.device, kind)

        known = torch.ones(len(w["cards"]), 1, device=self.device)
        known[NOTHING] = 0
        table = w["cards"] * known
        counts = there(views.counts)
        count = len(views)
        of = torch.repeat_interleave(torch.arange(count, device=self.device), counts)
        bags = table[there(views.bags)].sum(2)
        of_state = torch.cat([there(views.state, torch.float32), bags.flatten(1)], 1)
        card, target = table[there(views.cards)], table[there(views.targets)]
        options = there(views.options, torch.float32)
        both = card * bags[:, 0][of]
        of_option = torch.cat([options, card, target, both], 1)
        first = (of_state @ w["state"])[of] + of_option @ w["option"]
        second = (first.relu() @ w["second"] + w["second bias"]).relu()
        score = (second @ w["score"] + options @ w["direct"])[:, 0]
        top = torch.full((count,), -math.inf, device=self.device)
        top = top.scatter_reduce(0, of, score.detach(), "amax")
        sums = torch.zeros(count, device=self.device)
        sums = sums.index_add(0, of, (score - top[of]).exp())
        return score - top[of] - sums.log()[of]

    def learn(self, views: Views, steps) -> float:
        """One step. Returns how far its chances are from those to learn."""
        torch = self.torch
        steps.zero_grad(set_to_none=True)
        wanted = torch.from_numpy(views.chances).to(self.device)
        loss = -(wanted * self.logs(views)).sum() / len(views)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.weights.values()), 1.0)
        steps.step()
        least = -torch.special.xlogy(wanted, wanted).sum() / len(views)
        return float(loss.detach() - least)

    def chances(self, views: Views) -> np.ndarray:
        with self.torch.inference_mode():
            found = [
                self.logs(views.take(part)).exp().cpu().numpy()
                for part in np.array_split(np.arange(len(views)), -(-len(views) // 4096))
            ]
        return np.concatenate(found)


def train(
    cards: str | Path,
    path: str | Path,
    hours: float,
    workers: int,
    player: str | Path,
    placer: str | Path | None = None,
    device: str = "cpu",
    actors: Sequence[str] = (),
    size: Size = Size(),
    report: float = REPORT,
    batch: int = BATCH,
) -> Iterator[dict]:
    """Always starts anew, and saves the file with every report."""
    import torch

    if hours <= 0:
        raise ValueError("it needs some time")
    networks = self_play.needed(["player"], {"player": player, "placer": placer})
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    before = Pupil(shipped(TRAINED).network.weights, device)  # to compare
    pupil = Pupil.new(size, device)
    steps = torch.optim.AdamW(pupil.weights.values(), RATE, weight_decay=0.01)
    rng, whole = np.random.default_rng(0), hours * 3600
    known, joined, held = [], None, []
    learned = came = fresh = arrived = failed = taken = 0
    losses, next, jobs = [], FIRST_SEED, {}
    places = list(actors)[:workers] or [device]
    context = multiprocessing.get_context("spawn")
    pools = [
        ProcessPoolExecutor(
            workers // len(places) + (n < workers % len(places)), context,
            self_play.prepare, (cards, networks, place),
        )
        for n, place in enumerate(places)
    ]  # fmt: skip
    try:
        start = began = None
        while start is None or time.monotonic() - start < whole:
            while len(jobs) < 2 * workers:
                waiting = list(jobs.values())
                at = min(range(len(pools)), key=waiting.count)
                jobs[pools[at].submit(lessons, next)] = at
                next += GAMES
            timeout = 0 if joined and came * USES > learned else None
            done, _ = wait(jobs, timeout, return_when=FIRST_COMPLETED)
            for job in done:
                del jobs[job]
                found, bad = job.result()
                failed += bad
                arrived += 1
                if found is None:
                    if failed > 20 and not came:
                        raise RuntimeError("the engine does not finish these games")
                elif arrived % HELD == 1 or not held:
                    held.append(found)
                    while sum(map(len, held)) - len(held[0]) > CHECKS:
                        held.pop(0)
                else:
                    known.append(found)
                    came += len(found)
                    fresh += len(found)
            # Joining costs time, so not for every job.
            if fresh >= max(batch, (len(joined) if joined else 0) // 10):
                if start is None:  # waiting for the first ones does not count
                    start = began = time.monotonic()
                joined = Views.joined(known)
                if len(joined) > MOST:  # the oldest go
                    kept = np.arange(len(joined) - MOST, len(joined))
                    joined = joined.take(kept)
                known, fresh = [joined], 0
            if joined and came * USES > learned:
                gone = min(1.0, (time.monotonic() - start) / whole)
                warm = min(1.0, (taken + 1) / WARM_UP)
                slow = max(0.02, 0.5 * (1 + math.cos(math.pi * gone)))
                for group in steps.param_groups:
                    group["lr"] = RATE * warm * slow
                part = joined.take(rng.integers(len(joined), size=batch))
                losses.append(pupil.learn(part, steps))
                learned += batch
                taken += 1
            now = time.monotonic()
            if losses and (
                now - began > min(report, whole / 5) or now - start >= whole
            ):  # fmt: skip
                began, checks = now, Views.joined(held)
                about = {
                    "hours": round((now - start) / 3600, 2), "steps": taken,
                    "decisions": came, "failed": failed,
                    "surprise": round(float(np.mean(losses)), 4),
                    "agrees": round(agrees(checks, pupil.chances(checks)), 3),
                    "trained agrees": round(agrees(checks, before.chances(checks)), 3),
                }  # fmt: skip
                names = shipped(TRAINED).names
                fresh_file = Path(path).with_suffix(".new.npz")
                Model(names, pupil.network(), about).save(fresh_file)
                os.replace(fresh_file, path)  # never half a file
                yield about
                losses = []
    finally:
        for pool in pools:
            pool.shutdown(cancel_futures=True)
