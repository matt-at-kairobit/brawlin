"""Let the learned player improve by playing: choices that went well become likelier.

    for progress in train("data/cards.json", "data/training.npz", minutes=30):
        print(progress)

It plays league games in memory against itself, older versions of itself and the bots
that follow rules. Some start late, from the boards of another game. A second network, the critic, guesses how a game will end; what
turns out better than its guess gets encouraged (PPO). See docs/training.md.
"""

import json
import random
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

import numpy as np

from . import catalog, league
from .fight import Cards
from .game import Game
from .learned import (
    BAGS, Batch, LearnedPolicy, Model, Network, View, softmax,
)  # fmt: skip
from .shop import Stock

FIRST = 2.0  # what winning is worth on top, in places
GAMES = 48  # between two changes to the network
LEARNERS = 5  # seats of the player that learns
RULES = ("shop", "royals")  # a seat for each; older versions of us get the rest
LATE = 2  # shorter games that start from a late moment of each game
LATE_ROUNDS = 11  # that have been played by then, or more
LATE_HEALTH = (10, 40)  # at that moment, so that they last longer
MOST_FAILURES = 5  # crashed games before a run gives up
KEEP_EVERY = 10  # rounds of training until the present version joins the old ones
OLD_ONES = 8  # that still play
SHARPEN = 2.0  # at the start: our player's chances are too even to play well with
FORESIGHT = 0.97  # how far ahead a choice is held responsible: 1 is to the end
TIMES = 3  # that each decision is used
DECISIONS = 1024  # in one step
CLIP = 0.2  # how much likelier or less likely a choice may get at once
TOO_FAR = 0.03  # when the player has changed this much, wait for new games
RATE = 5e-4
CRITIC_RATE = 1e-3
CURIOSITY = 0.003  # keeps it from settling too early
CRITIC_HIDDEN = 64
ROUND = 1  # where a view has the round, in fifteenths


def reward(place: int) -> float:
    """About -1 for the last place to 1.6 for the first."""
    return (4.5 - place + FIRST * (place == 1)) / 4


# Playing


@dataclass
class Episode:
    """One player's decisions in one game."""

    views: list[View] = field(default_factory=list)
    rows: list[int] = field(default_factory=list)
    chances: list[float] = field(default_factory=list)
    place: int = 0


class Explorer(LearnedPolicy):
    """Chooses by chance, so that it finds out about other ways, and remembers it."""

    def __init__(self, cards, rng: random.Random, model: Model):
        super().__init__(cards, rng, model)
        self.episode = Episode()

    def _row(self, view: View, chances: np.ndarray) -> int:
        row = self.rng.choices(range(len(chances)), chances.tolist())[0]
        self.episode.views.append(view)
        self.episode.rows.append(row)
        self.episode.chances.append(float(chances[row]))
        return row


_tables = None  # in each worker


def _prepare(cards: str | Path) -> None:
    global _tables
    known = catalog.load(cards)
    _tables = known, Stock(known), Cards(known)


def _play(
    job: tuple[str, Model, Model],
) -> tuple[list[Episode], dict[str, list[int]]]:
    """One game and some that start from late moments in it: what the learners did in
    all of them, and the places of each kind of player in the first."""
    seed, model, old = job
    known, stock, cards = _tables
    rng = random.Random(seed)

    def chance() -> random.Random:
        return random.Random(rng.getrandbits(64))

    def table() -> list[tuple[str, league.Player]]:
        names = ["learner"] * LEARNERS + [*RULES]
        names += ["older"] * (league.SEATS - len(names))
        rng.shuffle(names)
        return [(name, player(name)) for name in names]

    def player(name: str) -> league.Player:
        if name in RULES:
            return league.PLAYERS[name](known, chance())
        return Explorer(known, chance(), model if name == "learner" else old)

    seats = table()
    game = Game(stock, cards, [player for _, player in seats], rng)
    moments = []
    while not game.over:
        game.play_round()
        if LATE and game.round >= LATE_ROUNDS and not game.over:
            moments.append(game.copy([None] * league.SEATS, chance()))
    game.places()
    places: dict[str, list[int]] = {}
    for (name, _), seat in zip(seats, game.seats, strict=True):
        places.setdefault(name, []).append(seat.place)
    episodes = _finished(seats, game)
    for moment in rng.choices(moments, k=LATE) if moments else ():
        seats = table()
        game = moment.copy([player for _, player in seats], chance())
        for seat in game.alive:
            seat.shop.health = max(seat.shop.health, rng.randint(*LATE_HEALTH))
        game.play()
        episodes += _finished(seats, game)
    return episodes, places


def _finished(seats: list[tuple[str, league.Player]], game: Game) -> list[Episode]:
    """What the learners did. Those who were out from the start did nothing."""
    found = []
    for (name, player), seat in zip(seats, game.seats, strict=True):
        if name == "learner" and player.episode.views:
            player.episode.place = seat.place
            found.append(player.episode)
    return found


# Learning


class Adam:
    """Steps that adapt to how steady each slope is."""

    def __init__(self, weights: dict[str, np.ndarray], rate: float):
        self.weights, self.rate, self.count = weights, rate, 0
        self.speed = {name: np.zeros_like(w) for name, w in weights.items()}
        self.power = {name: np.zeros_like(w) for name, w in weights.items()}

    def step(self, slopes: dict[str, np.ndarray], most: float = 0.5) -> None:
        size = float(np.sqrt(sum((slope**2).sum() for slope in slopes.values())))
        shrink = min(1.0, most / (size + 1e-8))
        self.count += 1
        for name, slope in slopes.items():
            slope = slope * shrink
            self.speed[name] += 0.1 * (slope - self.speed[name])
            self.power[name] += 0.001 * (slope * slope - self.power[name])
            move = self.speed[name] / (1 - 0.9**self.count)
            move = move / (np.sqrt(self.power[name] / (1 - 0.999**self.count)) + 1e-8)
            self.weights[name] -= (self.rate * move).astype(self.weights[name].dtype)


class Critic:
    """Guesses the reward at the end of the game from what there is now."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.weights = weights

    @classmethod
    def new(cls, state: int, vocabulary: int, seed: int = 0) -> "Critic":
        rng, wide = np.random.default_rng(seed), CRITIC_HIDDEN
        return cls({
            "state": rng.normal(0, state**-0.5, (state, wide)).astype(np.float32),
            "cards": rng.normal(0, 0.05, (len(BAGS), vocabulary, wide)).astype(np.float32),
            "bias": np.zeros(wide, np.float32),
            "second": rng.normal(0, wide**-0.5, (wide, wide)).astype(np.float32),
            "second bias": np.zeros(wide, np.float32),
            "guess": np.zeros((wide, 1), np.float32),
            "middle": np.zeros(1, np.float32),
        })  # fmt: skip

    def guess(self, batch: Batch) -> np.ndarray:
        return self._forward(batch)[0]

    def _forward(self, batch: Batch):
        w = self.weights
        first = batch.state @ w["state"] + w["bias"]
        first = first + sum(bag @ card for bag, card in zip(batch.bags, w["cards"]))
        first = np.maximum(first, 0)
        second = np.maximum(first @ w["second"] + w["second bias"], 0)
        return (second @ w["guess"] + w["middle"])[:, 0], first, second

    def learn(
        self, batch: Batch, ends: np.ndarray
    ) -> tuple[float, dict[str, np.ndarray]]:
        """The squared error against how it ended, and its slopes."""
        w = self.weights
        guess, first, second = self._forward(batch)
        off = guess - ends.astype(guess.dtype)
        back = (2 * off / len(off))[:, None]
        slopes = {"guess": second.T @ back, "middle": back.sum(axis=0)}
        back = (back @ w["guess"].T) * (second > 0)
        slopes["second"], slopes["second bias"] = first.T @ back, back.sum(axis=0)
        back = (back @ w["second"].T) * (first > 0)
        slopes["state"], slopes["bias"] = batch.state.T @ back, back.sum(axis=0)
        slopes["cards"] = np.stack([bag.T @ back for bag in batch.bags])
        return float((off**2).mean()), slopes


def encourage(
    network: Network, batch: Batch, rows: np.ndarray, before: np.ndarray,
    better: np.ndarray,
) -> tuple[dict[str, np.ndarray], float]:  # fmt: skip
    """Slopes that make choices likelier the better they turned out (PPO), and how far
    the player has moved from the one that made them.

    `rows` are the options chosen, `before` how likely they were, and `better` how much
    better than expected they went.
    """
    score, kept = network._forward(batch)
    chance = softmax(score, batch)
    now = chance[rows]
    ratio = now / before
    # Once a choice is much likelier than it was, or less, it is left alone.
    held = np.where(better > 0, ratio > 1 + CLIP, ratio < 1 - CLIP)
    push = np.where(held, 0.0, ratio * better)
    wrong = chance * push[batch.of]
    wrong[rows] -= push
    # Curiosity: a spread of chances is worth something in itself.
    logs = np.log(chance + 1e-12)
    spread = -np.add.reduceat(chance * logs, batch.starts)
    wrong += CURIOSITY * chance * (logs + spread[batch.of])
    moved = float((ratio - 1 - np.log(ratio + 1e-12)).mean())
    return network._slopes(batch, wrong / len(batch.starts), kept), moved


def credit(guesses: np.ndarray, end: float) -> np.ndarray:
    """How much better than expected each decision in a game went (GAE)."""
    after = np.append(guesses[1:], end)
    surprise, found, sofar = after - guesses, np.zeros(len(guesses)), 0.0
    for n in reversed(range(len(guesses))):
        found[n] = sofar = surprise[n] + FORESIGHT * sofar
    return found


class Trainer:
    """The player, its critic and the older versions, kept in one file."""

    def __init__(self, model: Model, seed: int = 0):
        weights = {name: w.copy() for name, w in model.network.weights.items()}
        self.model = Model(model.names, Network(weights), model.about)
        self.critic = None
        self.old: list[dict[str, np.ndarray]] = []
        self.rounds = self.games = 0
        self.rng = np.random.default_rng(seed)
        self._start()

    @classmethod
    def fresh(cls, model: Model) -> "Trainer":
        trainer = cls(model)
        for name in ("score", "direct"):
            trainer.model.network.weights[name] *= SHARPEN
        trainer.remember()
        return trainer

    def _start(self) -> None:
        self.player_steps = Adam(self.model.network.weights, RATE)
        self.critic_steps = self.critic and Adam(self.critic.weights, CRITIC_RATE)

    def remember(self) -> None:
        """The present version becomes one of the older ones."""
        now = {name: w.copy() for name, w in self.model.network.weights.items()}
        self.old.append(now)
        if len(self.old) > OLD_ONES:
            del self.old[self.rng.integers(1, len(self.old) - 1)]  # not the first or last

    def older(self) -> Model:
        weights = self.old[self.rng.integers(len(self.old))]
        return Model(self.model.names, Network(weights), {})

    def learn(self, episodes: Sequence[Episode]) -> dict[str, float]:
        """Improve with these games."""
        episodes = [episode for episode in episodes if episode.views]
        views = [view for episode in episodes for view in episode.views]
        size = len(self.model.names)
        first_time = self.critic is None
        if first_time:
            self.critic = Critic.new(len(views[0].state), size)
            self._start()
        guesses = np.concatenate([
            self.critic.guess(Batch(views[n : n + DECISIONS], size))
            for n in range(0, len(views), DECISIONS)
        ])  # fmt: skip
        parts = np.split(guesses, np.cumsum([len(e.views) for e in episodes])[:-1])
        ends = [reward(episode.place) for episode in episodes]
        better = np.concatenate([credit(*pair) for pair in zip(parts, ends)])
        targets = better + guesses
        if first_time:  # its guesses mean nothing yet, so it learns from the ends
            targets = np.concatenate([np.full(len(p), e) for p, e in zip(parts, ends)])
        known = 1 - np.var(targets - guesses) / (np.var(targets) + 1e-8)
        better = (better - better.mean()) / (better.std() + 1e-8)
        rows = np.concatenate([e.rows for e in episodes])
        before = np.concatenate([e.chances for e in episodes])
        moved, going = 0.0, not first_time
        for _ in range(TIMES):
            order = self.rng.permutation(len(views))
            for start in range(0, len(order), DECISIONS):
                part = order[start : start + DECISIONS]
                batch = Batch([views[n] for n in part], size)
                self.critic_steps.step(self.critic.learn(batch, targets[part])[1])
                if going:
                    chosen = batch.starts + rows[part]
                    slopes, moved = encourage(
                        self.model.network, batch, chosen, before[part], better[part]
                    )
                    going = moved < TOO_FAR
                    self.player_steps.step(slopes)
        return {"decisions": len(views), "moved": moved, "critic": float(known)}

    # Keeping it

    def save(self, path: str | Path) -> None:
        """Written next to it first, so that stopping halfway loses nothing."""
        path = Path(path)
        about = {
            "names": self.model.names, "about": self.model.about,
            "rounds": self.rounds, "games": self.games, "old": len(self.old),
        }  # fmt: skip
        arrays = {f"player/{k}": w for k, w in self.model.network.weights.items()}
        arrays |= {f"critic/{k}": w for k, w in self.critic.weights.items()}
        for steps, name in ((self.player_steps, "player"), (self.critic_steps, "critic")):
            arrays |= {f"{name} speed/{k}": w for k, w in steps.speed.items()}
            arrays |= {f"{name} power/{k}": w for k, w in steps.power.items()}
            about[f"{name} count"] = steps.count
        for n, weights in enumerate(self.old):
            arrays |= {f"old {n}/{k}": w for k, w in weights.items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        spare = path.with_name(path.stem + ".new.npz")
        np.savez(spare, about=np.array(json.dumps(about)), **arrays)
        spare.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "Trainer":
        with np.load(path, allow_pickle=False) as file:
            about = json.loads(str(file["about"]))
            groups: dict[str, dict[str, np.ndarray]] = {}
            for name in file.files:
                if name != "about":
                    group, key = name.split("/")
                    groups.setdefault(group, {})[key] = file[name]
        model = Model(about["names"], Network(groups["player"]), about["about"])
        trainer = cls(model, seed=about["rounds"])
        trainer.critic = Critic(groups["critic"])
        trainer._start()
        for steps, name in (
            (trainer.player_steps, "player"), (trainer.critic_steps, "critic"),
        ):  # fmt: skip
            steps.speed, steps.power = groups[f"{name} speed"], groups[f"{name} power"]
            steps.count = about[f"{name} count"]
        trainer.old = [groups[f"old {n}"] for n in range(about["old"])]
        trainer.rounds, trainer.games = about["rounds"], about["games"]
        return trainer

    def player(self) -> Model:
        about = {"training games": self.games, "first": FIRST}
        return Model(self.model.names, self.model.network, about)


def train(
    cards: str | Path,
    path: str | Path,
    minutes: float,
    workers: int = league.WORKERS,
) -> Iterator[dict]:
    """Go on with the training in this file, or start one from the imitation."""
    trainer = Trainer.load(path) if Path(path).exists() else Trainer.fresh(Model.load())
    until, failures = time.monotonic() + minutes * 60, 0
    with ProcessPoolExecutor(workers, initializer=_prepare, initargs=(cards,)) as pool:
        while time.monotonic() < until:
            began = time.monotonic()
            numbers = range(trainer.games, trainer.games + GAMES)
            jobs = [(f"training {n}", trainer.model, trainer.older()) for n in numbers]
            games = [pool.submit(_play, job) for job in jobs]
            errors = [error for game in games if (error := game.exception())]
            failures += len(errors)
            if failures >= MOST_FAILURES or len(errors) == len(games):
                raise RuntimeError(f"{failures} games crashed") from errors[-1]
            played = [game.result() for game in games if not game.exception()]
            episodes = [episode for found, _ in played for episode in found]
            result = trainer.learn(episodes)
            trainer.rounds += 1
            trainer.games += GAMES
            if trainer.rounds % KEEP_EVERY == 0:
                trainer.remember()
            trainer.save(path)
            places: dict[str, list[int]] = {}
            for _, found in played:
                for name, values in found.items():
                    places.setdefault(name, []).extend(values)
            mine = places["learner"]
            rounds = [view.state[ROUND] * 15 for e in episodes for view in e.views]
            yield {
                "round": trainer.rounds, "games": trainer.games,
                "seconds": round(time.monotonic() - began, 1),
                "won": round(mine.count(1) / len(mine), 3),
                **{name: round(mean(values), 2) for name, values in places.items()},
                **{name: round(value, 3) for name, value in result.items()},
                **({"crashed": repr(errors[-1])} if errors else {}),
                "late": round(float(np.mean(np.array(rounds) > 15.5)), 3),
            }  # fmt: skip
