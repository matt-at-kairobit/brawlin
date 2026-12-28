"""The value network: how a game will end for someone, judged from everything they have.

    for now in train("data/cards.json", "data/value.pt", hours=8, device="cuda"):
        print(now)
    judge = Judge.load("data/value.pt", engine)
    judge.values([tokens(shop.state(), shop.shown(), engine)])   # rewards, as in train.py

A transformer that sees one token for every thing (tokens.py) and answers with the
chances of each final place. It learns from new games all the time, so that no position
is used twice. Needs torch. See docs/value.md.
"""

import math
import multiprocessing
import os
import time
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import catalog, value_games
from .fast import Engine
from .tokens import AT, KINDS, PLAYER, THING, TRIBE_BITS, Facts, Tokens, facts
from .train import reward
from .value_games import Positions

PLACES = 8
SLOTS = 16  # that have a vector of their own; the number is told as well
SCALE = 64  # a power of 2, so that dividing by it loses nothing
NUMBERS = [AT["slot"], AT["group"], *range(AT["attack"], AT["tribes"])]
BANDS = (("1-7", 1, 7), ("8-14", 8, 14), ("15+", 15, 99))  # rounds, for the checks

BATCH = 1024
PARTS = 4  # of a batch, by size, so that short positions are not padded to the longest
POOL = 32  # batches that are shuffled together
KEEP = 0.5  # of the positions of a game, as they are much alike
RATE = 3e-4
WARM_UP = 500  # steps
DECAY = 0.01
GAMES = 8  # in one job
CHECK_GAMES = 1000  # that it never learns from
FIRST_SEED = 1 << 32  # of the games to learn from; those for checks count from 0
CHECKS = 40  # during the whole training


@dataclass(frozen=True)
class Size:
    width: int = 320
    layers: int = 8
    heads: int = 8


def seen(numbers: torch.Tensor) -> torch.Tensor:
    """Whole numbers as a network can use them: as they are, and with the large ones
    drawn together."""
    numbers = numbers.float()
    return torch.cat(
        [numbers / SCALE, numbers.sign() * numbers.abs().log1p() / 4], dim=-1
    )


class Network(nn.Module):
    def __init__(self, known: Facts, size: Size = Size()):
        super().__init__()
        self.size, width = size, size.width
        self.register_buffer("facts", torch.tensor(known.numbers))
        self.register_buffer("names", torch.tensor(known.names))
        # A card is what it is, what it is called and what the catalog says about it.
        self.card = nn.Embedding(len(known.numbers), width)
        self.name = nn.Embedding(int(known.names.max()) + 1, width)
        self.fact = nn.Linear(known.numbers.shape[1], width, bias=False)
        self.place = nn.Embedding(len(KINDS) * SLOTS, width)
        self.thing = nn.Linear(2 * len(NUMBERS) + 1 + TRIBE_BITS, width)
        self.before = nn.Linear(width, width, bias=False)
        self.player = nn.Linear(2 * len(PLAYER), width)
        layer = nn.TransformerEncoderLayer(
            width, size.heads, 4 * width, 0.0, "gelu", batch_first=True, norm_first=True
        )
        self.layers = nn.TransformerEncoder(
            layer, size.layers, nn.LayerNorm(width), enable_nested_tensor=False
        )
        self.places = nn.Linear(width, PLACES)
        for table in (self.card, self.name, self.place):
            nn.init.normal_(table.weight, std=0.02)
        nn.init.zeros_(self.places.weight)
        nn.init.zeros_(self.places.bias)

    def inputs(self, things: torch.Tensor) -> torch.Tensor:
        """The numbers of each thing, apart from which card it is and where."""
        tribes = things[..., AT["tribes"]]
        bits = tribes[..., None] >> torch.arange(TRIBE_BITS, device=things.device) & 1
        changed = (tribes >= 0)[..., None]
        return torch.cat([seen(things[..., NUMBERS]), changed, bits * changed], dim=-1)

    def table(self, player: torch.Tensor, things: torch.Tensor) -> torch.Tensor:
        """A row for the player, and one for each thing."""
        # In full precision: half would round the larger numbers.
        with torch.autocast(player.device.type, enabled=False):
            cards = self.card.weight + self.name(self.names) + self.fact(self.facts)
            cards = cards * (self.names > 0)[:, None]  # none is nothing at all
            slot = things[..., AT["slot"]].clamp(max=SLOTS - 1)
            here = cards[things[..., AT["card"]]]
            here = here + self.before(cards[things[..., AT["before"]]])
            here = here + self.place(things[..., AT["kind"]] * SLOTS + slot)
            here = here + self.thing(self.inputs(things))
            first = self.player(seen(player))[:, None]
        return torch.cat([first, here], dim=1)

    def forward(
        self, player: torch.Tensor, things: torch.Tensor, empty: torch.Tensor
    ) -> torch.Tensor:
        """Scores for each place. `empty` marks the rows that only fill up."""
        row = self.table(player, things)
        empty = torch.cat([empty.new_zeros(len(empty), 1), empty], dim=1)
        row = self.layers(row, src_key_padding_mask=empty)
        return self.places(row[:, 0]).float()


def padded(positions: Positions, device="cpu") -> tuple[torch.Tensor, ...]:
    """What `Network` takes."""
    counts = positions.counts
    full = np.arange(max(counts.max(), 1)) < counts[:, None]
    things = np.zeros((*full.shape, len(THING)), np.int64)
    things[full] = positions.things
    rows = positions.player, things, ~full
    return tuple(torch.from_numpy(row).to(device, non_blocking=True) for row in rows)


def _with_moves_left(kept: dict) -> dict:
    """A network from before the player's row had this number: now it ignores it."""
    if kept["layout"][0] != list(PLAYER[:-1]) or PLAYER[-1] != "moves left":
        return kept
    old = kept["network"]["player.weight"]
    plain, small = old.chunk(2, dim=1)  # as in `seen`
    none = old.new_zeros(len(old), 1)
    weight = torch.cat([plain, none, small, none], dim=1)
    return kept | {
        "layout": [list(PLAYER), *kept["layout"][1:]],
        "network": kept["network"] | {"player.weight": weight},
        "steps": None,  # the optimizer starts afresh
    }


class Judge:
    """A network to ask, with all it takes to go on training it."""

    kind = Network

    def __init__(self, network: Network, cards: list[int], device="cpu"):
        self.network, self.cards = network.to(device), cards
        self.device = torch.device(device)
        self.about = {"steps": 0, "games": 0, "positions": 0, "seconds": 0.0}
        self.steps = None  # the state of the optimizer
        self.rewards = torch.tensor(
            [reward(place) for place in range(1, PLACES + 1)], device=self.device
        )

    @classmethod
    def new(cls, engine: Engine, size: Size = Size(), device="cpu") -> "Judge":
        torch.manual_seed(0)
        return cls(cls.kind(facts(engine), size), list(engine.catalog), device)

    @classmethod
    def load(cls, path: str | Path, engine: Engine, device="cpu") -> "Judge":
        kept = _with_moves_left(torch.load(path, map_location="cpu", weights_only=True))
        if kept["cards"] != list(engine.catalog):
            raise ValueError("this network learned with another card catalog")
        if kept["layout"] != [list(PLAYER), list(THING), list(KINDS)]:
            raise ValueError("this network learned with other tokens")
        if ("score.weight" in kept["network"]) != hasattr(cls.kind, "decide"):
            raise ValueError(f"{path} is another kind of network")
        judge = cls(cls.kind(facts(engine), Size(**kept["size"])), kept["cards"], device)
        judge.network.load_state_dict(kept["network"])
        judge.about, judge.steps = kept["about"], kept["steps"]
        return judge

    def save(self, path: str | Path) -> None:
        """Written next to it first, so that stopping halfway loses nothing."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        spare = path.with_name(path.name + ".new")
        torch.save(
            {
                "size": asdict(self.network.size), "cards": self.cards,
                "layout": [list(PLAYER), list(THING), list(KINDS)],
                "network": self.network.state_dict(), "about": self.about,
                "steps": self.steps,
            },
            spare,
        )  # fmt: skip
        spare.replace(path)

    def _half(self):
        """Half precision, where that is fast."""
        return torch.autocast(
            self.device.type, torch.bfloat16, enabled=self.device.type == "cuda"
        )

    @torch.inference_mode()
    def chances(self, positions: Positions) -> np.ndarray:
        """Of each place, for each position."""
        out = np.empty((len(positions), PLACES), np.float32)
        order = np.argsort(positions.counts, kind="stable")
        self.network.eval()
        for start in range(0, len(order), BATCH):
            part = order[start : start + BATCH]
            with self._half():
                scores = self.network(*padded(positions.take(part), self.device))
            out[part] = scores.softmax(-1).cpu().numpy()
        return out

    def values(self, positions: Positions | Sequence[Tokens]) -> np.ndarray:
        """The reward to expect for each, as the critic in train.py gives it."""
        if not isinstance(positions, Positions):
            positions = Positions.of(positions)
        return self.chances(positions) @ self.rewards.cpu().numpy()

    def learn(self, positions: Positions, steps: torch.optim.Optimizer) -> float:
        """One step. Returns how surprising the places were."""
        self.network.train()
        steps.zero_grad(set_to_none=True)
        total = 0.0
        for part in np.array_split(np.argsort(positions.counts), PARTS):
            some = positions.take(part)
            places = torch.from_numpy(some.places.astype(np.int64) - 1).to(self.device)
            with self._half():
                scores = self.network(*padded(some, self.device))
            loss = nn.functional.cross_entropy(scores, places, reduction="sum")
            loss = loss / len(positions)
            loss.backward()
            total += loss.detach()
        nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
        steps.step()
        return float(total)


# How good it is


def surprises(chances: np.ndarray, positions: Positions) -> np.ndarray:
    """How surprising each place was: 0 if it was certain."""
    true = chances[np.arange(len(positions)), positions.places - 1]
    return -np.log(np.maximum(true, 1e-9))


def margin(numbers: np.ndarray, games: np.ndarray) -> float:
    """How far chance may have moved the mean. Decisions of one game share how it ended,
    so it is the games that count, and not the decisions."""
    _, of = np.unique(games, return_inverse=True)
    sums = np.bincount(of, numbers - numbers.mean())
    return float(1.96 * np.sqrt((sums**2).sum()) / len(numbers))


def explained(guesses: np.ndarray, positions: Positions) -> dict[str, float]:
    """How much of the differences in reward these guesses explain, by round: 1 is all,
    and 0 is no better than always expecting the average."""
    found, ends = {}, positions.rewards
    for name, first, last in (*BANDS, ("all", 1, 99)):
        part = (positions.rounds >= first) & (positions.rounds <= last)
        if part.sum() > 1:
            off = np.mean((guesses[part] - ends[part]) ** 2)
            spread = np.var(ends[part])  # none if all ended the same
            found[name] = float(1 - off / spread) if spread else float("nan")
    return found


def fitted(guesses: np.ndarray, positions: Positions) -> np.ndarray:
    """The best straight line through these guesses for each round. The critic learned
    from games against other players, so this is what it could do at most. It is fitted
    on the very games it is measured on, which favours it a little."""
    out = np.empty(len(guesses))
    for number in np.unique(positions.rounds):
        part = positions.rounds == number
        table = np.stack([guesses[part], np.ones(part.sum())], 1)
        line = np.linalg.lstsq(table, positions.rewards[part], rcond=None)[0]
        out[part] = table @ line
    return out


# Training


class Games:
    """New positions without end, played by other processes and well shuffled."""

    def __init__(self, cards: str | Path, workers: int, first: int, keep: float = KEEP):
        # Each process does one thing at a time.
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(name, "1")
        self.pool = ProcessPoolExecutor(
            workers, multiprocessing.get_context("spawn"), value_games.prepare, (cards,)
        )
        self.workers, self.next = workers, first
        self.keep, self.played, self.failed = keep, 0, 0
        self.waited = 0.0  # seconds, for games that were not finished yet

    def __enter__(self) -> "Games":
        return self

    def __exit__(self, *_) -> None:
        self.pool.shutdown(cancel_futures=True)

    def for_checks(self, count: int) -> Positions:
        jobs = [
            self.pool.submit(
                value_games.play, range(n, min(n + GAMES, count)), critic=True
            )
            for n in range(0, count, GAMES)
        ]
        return Positions.joined([part for job in jobs if (part := job.result()[0])])

    def batches(self, size: int, pool: int) -> Iterator[Positions]:
        jobs, waiting, rng = deque(), [], np.random.default_rng(self.next)
        while True:
            while sum(map(len, waiting)) < 2 * pool:
                while len(jobs) < 3 * self.workers:
                    seeds = range(self.next, self.next + GAMES)
                    job = self.pool.submit(value_games.play, seeds, keep=self.keep)
                    jobs.append(job)
                    self.next += GAMES
                before = time.monotonic()
                found, failed = jobs.popleft().result()
                self.waited += time.monotonic() - before
                self.played += GAMES - failed
                self.failed += failed
                if found:
                    waiting.append(found)
                elif self.failed > max(100, self.played):
                    raise RuntimeError("the engine cannot finish most of these games")
            # Half of them go, the others are shuffled again with what comes next.
            positions = Positions.joined(waiting)
            order = rng.permutation(len(positions))
            cut = len(order) // 2 // size * size
            for start in range(0, cut, size):
                yield positions.take(order[start : start + size])
            waiting = [positions.take(order[cut:])]


def train(
    cards: str | Path,
    path: str | Path,
    hours: float,
    workers: int,
    device: str = "cpu",
    size: Size = Size(),
    batch: int = BATCH,
    pool: int | None = None,
    check_games: int = CHECK_GAMES,
    keep: float = KEEP,
) -> Iterator[dict]:
    """Learn until it has trained for this long in all, and go on from the file if there
    is one. Tells first how good the critic is, and then its own progress."""
    engine = Engine(catalog.load(cards))
    if Path(path).exists():
        judge = Judge.load(path, engine, device)
        if judge.network.size != size:
            raise ValueError(f"the network in {path} has another size than {size}")
    else:
        judge = Judge.new(engine, size, device)
    about, whole = judge.about, hours * 3600
    steps = torch.optim.AdamW(judge.network.parameters(), RATE, weight_decay=DECAY)
    if judge.steps:
        steps.load_state_dict(judge.steps)
    with Games(cards, workers, FIRST_SEED + about["games"], keep) as games:
        check = games.for_checks(check_games)
        yield {"check positions": len(check), "critic": explained(check.critic, check)}
        yield {"critic, fitted": explained(fitted(check.critic, check), check)}
        before, already = time.monotonic(), about["seconds"]
        losses, began, sofar = [], before, about["positions"]
        for positions in games.batches(batch, pool or POOL * batch):
            if about["seconds"] >= whole:
                break
            gone = about["seconds"] / whole
            warm = min(1.0, (about["steps"] + 1) / WARM_UP)
            for group in steps.param_groups:
                group["lr"] = RATE * warm * (0.02 + 0.49 * (1 + math.cos(math.pi * gone)))
            losses.append(judge.learn(positions, steps))
            about["steps"] += 1
            about["positions"] += len(positions)
            about["seconds"] = already + time.monotonic() - before
            done = about["seconds"] >= whole
            if time.monotonic() - began >= whole / CHECKS or done:
                about["games"] = games.next - FIRST_SEED
                judge.steps = steps.state_dict()
                judge.save(path)
                spent = time.monotonic() - began
                yield {
                    "hours": round(about["seconds"] / 3600, 2), "steps": about["steps"],
                    "games": about["games"], "failed": games.failed,
                    "positions a second": round((about["positions"] - sofar) / spent),
                    "waiting for games": round(games.waited / spent, 2),
                    "surprise": round(float(np.mean(losses)), 4),
                    "explained": explained(judge.values(check), check),
                }  # fmt: skip
                # The time that checking takes does not count.
                now = time.monotonic()
                before, already = now, about["seconds"]
                losses, began, sofar = [], now, about["positions"]
                games.waited = 0.0
