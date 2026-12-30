"""Many games at once, by players of every kind, for a network that is asked by all of
them together.

    prepare("data/cards.json", {"player": "data/player.pt"}, "cuda:0")   # in each process
    done = play([Match(seed, ["searcher"] * 5 + ["trained"] * 3) for seed in range(8)])

Kinds of players:
    trained      the small network that is in the engine
    critic       trained, with a search judged by the critic, by the rule of ahead.py
    network      the same, judged by the value network
    player       the large network of player.py, without a search
    searcher     the player with a search, judged by itself: what it learns from
    champion     another large player that stays as it is: the one to beat
    finisher     the small network that finishes the turns of a search, by itself

The three large ones can have a network that places their characters (placing_net.py), also at
the end of every line of a search. Without one, they stand where the rules say.

In a search the trained player finishes the turns, or another small network that is given
as "finisher" (finisher.py).

`play` can keep decisions to learn from. Needs torch only for the large networks.
See docs/player.md.
"""

import math
import random
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field, fields, replace
from functools import partial
from pathlib import Path

import numpy as np

from . import builds, catalog, specialist
from .builds import Build
from .fast import Engine
from .fast_game import FastGame
from .fast_player import Mind, Turn
from .fast_search import Search
from .fast_shop import FastShop
from .learned import KINDS, TRAINED, Model, shipped
from .placing import plain
from .placing import seen as board_seen
from .protocol import Zone
from .specialist import Special
from .themes import STAY_SMALL, Gift, Gifts, plan, spells, themed
from .tokens import PLAYER, Tokens, about, cards_at, tokens
from .value_games import LOOSE, Positions

SIDES = "trained", "critic", "network", "player", "searcher", "champion", "finisher"
PLACERS = {  # which network places the characters of whom, if there is one
    "player": "placer", "searcher": "placer", "champion": "champion placer",
}  # fmt: skip
END = KINDS.index("end turn")
# Of the player's numbers, what cannot matter in the next fight.
IDLE = {
    n for n, name in enumerate(PLAYER)
    if name in ("gold", "xp", "bought", "locked", "done", "moves left")
}  # fmt: skip
SMALL = "trained", "finisher"  # they never search
LEARNING = "player", "searcher"
SEARCHERS = "critic", "network", "searcher"
SEATS = 8
NEEDS = {
    "network": "network", "player": "player", "searcher": "player",
    "champion": "champion", "finisher": "finisher",
}  # fmt: skip
LEAST = 0.08  # as in ahead.py: how likely an option must be to be tried
MOST = 3
WORLDS = 16

# For the search of `searcher`, which gives a chance to every option.
TRIED = 6  # options, the likeliest
LIKELY = 0.02  # none less likely, but for one by chance
TRIES = 16  # worlds: with 4, luck decides too much once the player is good
BETA = 50.0  # how much a better value counts: measured, see docs/player.md
SEARCHED = 0.5  # of the decisions; for the others it plays without

_mind = _search = None  # in each process
_finisher = None  # who finishes the turns in a search
_tries, _beta = TRIES, BETA
_nets: dict = {}  # who to ask, by the names in `prepare`


@dataclass(frozen=True)
class Decisions:
    """Many decisions. `options` has the rows of tokens.about for all, one decision after
    the other, and `chances` what is to be learned for each."""

    positions: Positions
    options: np.ndarray
    counts: np.ndarray  # of the options of each
    chances: np.ndarray

    def __len__(self) -> int:
        return len(self.counts)

    def take(self, chosen: np.ndarray) -> "Decisions":
        counts = self.counts[chosen]
        starts = (np.cumsum(self.counts) - self.counts)[chosen]
        within = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        rows = np.repeat(starts, counts) + within
        return Decisions(
            self.positions.take(chosen), self.options[rows], counts, self.chances[rows]
        )

    @classmethod
    def of(cls, seen: Sequence[Tokens], options, chances=None) -> "Decisions":
        counts = np.array([len(rows) for rows in options])
        if chances is None:
            chances = [np.zeros(count, np.float32) for count in counts]
        return cls(
            Positions.of(seen), np.concatenate(options), counts, np.concatenate(chances)
        )

    @classmethod
    def joined(cls, parts: Sequence["Decisions"]) -> "Decisions":
        rest = [
            np.concatenate([getattr(part, name.name) for part in parts])
            for name in fields(cls)[1:]
        ]
        return cls(Positions.joined([part.positions for part in parts]), *rest)

    def ending(self, known: np.ndarray | bool) -> "Decisions":
        """Without the places where it is not known, so that those are not learned."""
        places = np.where(known, self.positions.places, 0)
        return replace(self, positions=replace(self.positions, places=places))


@dataclass
class Match:
    """A game to play, and what became of it."""

    seed: int
    sides: Sequence[str]
    standing: tuple[int, ...] = ()  # seats, best first; empty if the engine gave up
    looked: dict[str, int] = field(default_factory=dict)  # decisions searched, by side
    changed: dict[str, int] = field(default_factory=dict)
    gifts: Gifts | None = None  # boards that players get on the way (themes.py)
    given: dict[int, Gift] = field(default_factory=dict)  # those that they got, by seat
    builds: dict = field(default_factory=dict)  # who goes for one (builds.py), by seat
    committed: dict[int, int] = field(default_factory=dict)  # from which round
    built: dict[int, tuple] = field(default_factory=dict)  # the last board: count
    free: dict[int, int] = field(default_factory=dict)  # the round when that was over
    special: Special | None = None  # what the learning seats are to learn

    @property
    def places(self) -> np.ndarray:
        """Of each seat, from 1."""
        found = np.empty(len(self.sides), int)
        found[list(self.standing)] = np.arange(1, len(self.sides) + 1)
        return found


@dataclass(frozen=True)
class Record:
    """Which decisions to keep: a share of those of `side`. A searcher keeps only what
    it searched."""

    side: str
    keep: float = 1.0


def prepare(
    cards: str | Path,
    networks: dict[str, str | Path],
    device: str,
    tries: int = TRIES,
    beta: float = BETA,
) -> None:
    """`networks` has files for "network" (value.py), and for "player" and "champion"
    (player.py); and if they are not to be placed by the rules, "placer" and "champion
    placer" (placing_net.py). "finisher" is a small network (finisher.py) that finishes
    the turns in a search. `tries` and `beta` are for the search of `searcher`."""
    global _mind, _search, _finisher, _tries, _beta
    _tries, _beta = tries, beta
    engine = Engine(catalog.load(cards))
    _mind, _search = Mind(engine, shipped(TRAINED)), Search(engine)
    _finisher = _mind
    if path := networks.get("finisher"):
        model = Model.load(path)
        if model.names != shipped(TRAINED).names:
            raise ValueError(f"{path} knows other cards")  # and would mislead the critic
        _finisher = Mind(engine, model)
    _nets.clear()
    if set(networks) - {"finisher"}:
        import torch

        torch.set_num_threads(1)  # there are many processes
    if path := networks.get("network"):
        from .value import Judge

        _nets["network"] = Judge.load(path, engine, device)
    for name in ("player", "champion"):
        if path := networks.get(name):
            from .player import Player

            _nets[name] = Player.load(path, engine, device)
    for name in set(PLACERS.values()):
        if path := networks.get(name):
            from .placing_net import Placer

            _nets[name] = Placer.load(path, engine, device)


def needed(
    sides: Sequence[str], networks: dict[str, str | Path | None]
) -> dict[str, str | Path]:
    """Those of the networks that these players ask. All but the placers
    and the finisher must be there."""
    found = {}
    for side in sides:
        if side in NEEDS:
            if not (path := networks.get(NEEDS[side])):
                raise FileNotFoundError(f"no file for the {NEEDS[side]}")
            found[NEEDS[side]] = path
        if path := networks.get(PLACERS.get(side)):
            found[PLACERS[side]] = path
        if side in SEARCHERS and (path := networks.get("finisher")):
            found["finisher"] = path
    for path in found.values():
        if not Path(path).exists():
            raise FileNotFoundError(f"there is no {path}")
    return dict(sorted(found.items()))


def check_search(tries: int, beta: float) -> None:
    if tries < 1 or beta < 0:
        raise ValueError("a search needs at least one world, and a beta of 0 or more")


def best_kind(options: np.ndarray, chances: np.ndarray) -> int:
    """The likeliest of the likeliest kind, as `favourite` in learned.py."""
    kinds = options[:, 0]
    kind = np.bincount(kinds, chances, len(KINDS)).argmax()
    return int(np.where(kinds == kind, chances, -1).argmax())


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


def improved(
    chances: np.ndarray, tried: Sequence[int], values: np.ndarray, beta: float = BETA
) -> np.ndarray:
    """New chances: each times exp(beta x value). Options that were not tried count as
    average, so together they stay about as likely as they were."""
    tried = np.asarray(tried)
    worth = values.mean(axis=1)
    before = np.maximum(chances[tried], LIKELY)  # so that a good surprise can grow
    middle = np.average(worth, weights=before)
    raised = beta * (worth - middle)
    top = max(raised.max(), 0.0)
    new = chances * np.exp(-top)
    new[tried] = before * np.exp(raised - top)
    return new / new.sum()


def tries(
    chances: np.ndarray, first: int, rng: random.Random, liked: Sequence[int] = ()
) -> list[int]:
    """What a searcher looks at: the likeliest, and one of the others by chance. That is
    one of those that are `liked`, if there are any."""
    order = [int(n) for n in np.argsort(-chances) if n != first]
    likely = [n for n in order if chances[n] >= LIKELY][: TRIED - 1]
    others = [n for n in order if n not in likely]
    others = [n for n in others if n in liked] or others
    return [first, *likely, *rng.sample(others, min(1, len(others)))]


# Playing. Players are generators: they yield what they ask a network, and are sent the
# answer. Everyone goes on until they need one, and then all are asked at once.


@dataclass
class _Going:
    match: Match
    game: FastGame
    turns: list[Turn]
    luck: list[random.Random]
    players: dict[int, Generator] = field(default_factory=dict)  # by seat, this round
    kept: list[tuple] = field(default_factory=list)
    # How many of them were kept, of all seats, before nothing was left to come for this
    # one that it could not know: a gift, or a build that it was made to go for.
    before: dict[int, float] = field(default_factory=dict)


def _round(
    going: _Going, seat: int, record: Record | None, loose: int, watch=None, heard=None
) -> Generator:
    game, turn, rng = going.game, going.turns[seat], going.luck[seat]
    side = going.match.sides[seat]
    shop, round = game.shop(seat), game.table().round
    keep = record.keep if record and record.side == side else 0
    placer = PLACERS.get(side)
    placer = placer if placer in _nets else None
    while True:
        if turn.ending(shop):
            if placer:
                yield from _placed(placer, [(shop, partial(turn.place, shop))])
                placer = None
            move = turn.choose(shop)
        else:
            row, target = yield from _decided(going, seat, side, turn, shop, rng, keep)
            if heard and len(target) > 1:
                heard(turn, shop, target)
            if loose and rng.randrange(1000) < loose:
                row = rng.choices(range(len(target)), target)[0]
            if placer and turn.options(shop)[row][0] == END:
                yield from _placed(placer, [(shop, partial(turn.place, shop))])
                placer = None
            move = turn.take(shop, row)
        if shop.moves()[move][0] == 0:
            if watch:
                watch(going.match, round, shop)
            build, special = going.match.builds.get(seat), going.match.special
            if build or special:
                name = build.name if build else special.name
                made = builds.count(_mind.engine, name, shop.state())
                going.match.built[seat] = made
            if build:
                since = going.match.committed.get(seat, round)
                if seat in going.match.committed and build.there(made, round - since + 1):
                    going.match.free.setdefault(seat, round)
                    if going.before.get(seat) == math.inf:
                        going.before[seat] = len(going.kept)
        game.apply(seat, move)
        table = game.table()
        if table.over or table.round != round or table.seats[seat].ready:
            return


def _decided(going, seat, side, turn, shop, rng, keep) -> Generator:
    """The option to play, by its row, and the chances of all."""
    match, seen, rows = going.match, None, None
    if side in ("player", "searcher", "champion"):
        rows = turn.options(shop)
        if len(rows) == 1:
            return 0, [1.0]
        seen = tokens(shop.state(), shop.shown(), _mind.engine)
        rows = about(rows, seen)
        chances = yield "champion" if side == "champion" else "player", (seen, rows)
        if (wanted := _pulled(going, seat, seen, rows, chances)) is not None:
            if match.special and keep and (keep >= 1 or rng.random() < keep):
                # How it ends, but not the choices, which are not its own.
                nothing = np.zeros(len(rows), np.float32)
                going.kept.append((seat, seen, rows, nothing))
            return best_kind(rows, wanted), wanted  # nothing to learn from
        first = best = best_kind(rows, chances)
        tried = [first]
        if side == "searcher":
            if rng.random() >= SEARCHED:
                return first, chances
            liked = []
            if match.special:
                liked = builds.bringing(_mind.engine, match.special.name, seen, rows)
            tried = tries(chances, first, rng, liked)
            placer = PLACERS[side] if PLACERS[side] in _nets else None
            values = yield from _tried(turn, shop, rng, _tries, tried, "player", placer)
            chances = improved(chances, tried, values, _beta)
            best = best_kind(rows, chances)
    else:
        thought = turn.think(shop)
        chances, kinds = thought.chances, thought.view.options[:, : len(KINDS)]
        if seat in match.builds and len(chances) > 1:
            seen = tokens(shop.state(), shop.shown(), _mind.engine)
            rows = about(turn.options(shop), seen)
            if (wanted := _pulled(going, seat, seen, rows, chances)) is not None:
                return best_kind(rows, wanted), wanted
        first = best = best_kind(kinds.argmax(1)[:, None], chances)
        if side not in SMALL:
            order = map(int, np.argsort(-chances))
            others = [n for n in order if n != first and chances[n] >= LEAST]
            tried = [first, *others[: MOST - 1]]
            if len(tried) > 1:
                judge = None if side == "critic" else "network"
                found = yield from _tried(turn, shop, rng, WORLDS, tried, judge)
                best = tried[chosen(found)]
    if side not in SMALL and len(tried) > 1:
        match.looked[side] = match.looked.get(side, 0) + 1
        match.changed[side] = match.changed.get(side, 0) + (best != first)
    if len(chances) > 1 and keep and (keep >= 1 or rng.random() < keep):
        if seen is None:
            seen = tokens(shop.state(), shop.shown(), _mind.engine)
            rows = about(turn.options(shop), seen)
        going.kept.append((seat, seen, rows, np.asarray(chances, np.float32)))
    return best, chances


def _pulled(going: _Going, seat: int, seen: Tokens, rows, chances) -> np.ndarray | None:
    """The chances for someone who goes for a build now, and since when that is."""
    match = going.match
    if seat not in match.builds or seat in match.free:
        return None
    round = going.game.table().round
    found = builds.pulled(match.builds[seat], round, seen, rows, chances, _mind.engine)
    if found is not None and seat not in match.committed:
        match.committed[seat] = round
        # Until it plays on freely. A specialist is to learn what the build leads to.
        going.before[seat] = len(going.kept) if match.special else math.inf
    return found


def _placed(placer: str, waiting: Sequence[tuple[FastShop, Callable]]) -> Generator:
    """Asks where everyone is to stand in these shops, and tells whom it concerns."""
    boards: dict[tuple, list] = {}
    for shop, place in waiting:
        if key := _fighting(shop.state()):
            boards.setdefault(key, []).append((shop, place))
    if not boards:
        return
    # In many lines of a search, the turn ends with the same board.
    seen = [board_seen(plain(same[0][0])[0]) for same in boards.values()]
    layouts = yield f"place {placer}", seen
    for layout, same in zip(layouts, boards.values(), strict=True):
        for _, place in same:
            place(layout)


def _fighting(state: Sequence[int]) -> tuple | None:
    """What the next fight depends on, or nothing if there is nobody to move."""
    start, wide = cards_at(state)
    end = start + state[start - 1] * wide
    rows = [tuple(state[n : n + wide]) for n in range(start, end, wide)]
    rows = [row for row in rows if row[1] in (Zone.CHARACTER, Zone.TREASURE)]
    if sum(row[1] == Zone.CHARACTER for row in rows) < 2:
        return None
    head = state[: start - 1]
    return tuple(v for n, v in enumerate(head) if n - 1 not in IDLE), *rows


def _tried(turn, shop, rng, count, tried, judge, placer=None) -> Generator:
    """The value of these options in each of `count` worlds."""
    worlds = [rng.getrandbits(64) for _ in range(count)]
    if judge is None:  # the critic, which is in the engine
        return _search.values(turn, shop, worlds, tried, finisher=_finisher)
    if placer:
        lines = _search.start(turn, shop, worlds, tried, _finisher)
        yield from _placed(placer, [(line.shop, line.place) for line in lines])
        flat = [line.finish() for line in lines]
    else:
        ends = _search.ends(turn, shop, worlds, tried, finisher=_finisher)
        flat = [end for row in ends for end in row]
    # A number is what being knocked out is worth.
    alive = [n for n, end in enumerate(flat) if not isinstance(end, float)]
    values = np.array([end if isinstance(end, float) else 0.0 for end in flat])
    if alive:
        shops = [flat[n] for n in alive]
        seen = [tokens(end.state(), end.shown(), _mind.engine) for end in shops]
        values[alive] = yield f"judge {judge}", seen
    return values.reshape(len(tried), -1)


def play(
    matches: Sequence[Match],
    record: Record | None = None,
    loose: int = 0,
    ended: Callable[[Match, FastGame], None] | None = None,
    watch: Callable[[Match, int, FastShop], None] | None = None,
    heard: Callable[[Turn, FastShop, Sequence[float]], None] | None = None,
    deal: Callable[[Match], FastGame] | None = None,
) -> Decisions | None:
    """Plays them all to the end, and fills them in. Returns the decisions to learn from.
    `loose` choices of a thousand are left to chance, by how likely each option is.
    `ended` gets every game that is over, to look at, and `watch` every round and shop
    when someone ends the turn. `heard` gets every decision before it is played, with the
    chances of its options. `deal` makes the game, if it is to be another kind."""
    active = [
        _Going(
            match, deal(match) if deal else FastGame(_mind.engine, match.seed),
            [Turn(_finisher if one == "finisher" else _mind) for one in match.sides],
            [random.Random(f"{match.seed} {seat}") for seat in range(len(match.sides))],
        )
        for match in matches
    ]  # fmt: skip
    kept = []
    answers: dict[tuple[int, int], object] = {}
    while active:
        asked: dict[str, list] = {}
        for going in list(active):
            try:
                _go_on(going, answers, asked, record, loose, watch, heard)
            except RuntimeError:  # of the engine, about a rule it does not manage
                active.remove(going)
                continue
            if not going.players:  # the game is over
                active.remove(going)
                going.match.standing = going.game.standing
                if ended:
                    ended(going.match, going.game)
                if going.kept:
                    kept.append(_kept(going))
        answers = _answers(asked)
    return Decisions.joined(kept) if kept else None


def _go_on(
    going: _Going, answers: dict, asked: dict, record, loose: int, watch=None, heard=None
) -> None:
    """Until everyone in this game waits for an answer, or it is over."""
    game, players = going.game, going.players
    mine = []
    while True:
        if not players:
            if going.match.gifts:
                _give(going)
            for seat in game.waiting:
                players[seat] = _round(going, seat, record, loose, watch, heard)
        if not players:
            return
        for seat, player in list(players.items()):
            if any(seat == other for other, _, _ in mine):
                continue
            try:
                kind, what = player.send(answers.pop((id(going), seat), None))
                mine.append((seat, kind, what))
            except StopIteration:
                del players[seat]
        if players:
            break
    for seat, kind, what in mine:
        asked.setdefault(kind, []).append(((id(going), seat), what))


def _give(going: _Going) -> None:
    match, game = going.match, going.game
    gifts, round, waiting = match.gifts, game.table().round, set(game.waiting)
    if round == 1:
        match.gifts = gifts = _suited(gifts, match.seed, game)
        for seat, name in gifts.builds.items():
            match.builds[seat] = Build(name, seen=True, enough=builds.ENOUGH)
        if match.special:
            # Whoever gets a board sells it again, if left alone, and then nobody sees
            # what it is good for. So as long as there is a bonus they stay with it.
            name = match.special.name
            given = [seat for seat, gift in gifts.gifts.items() if gift.name == name]
            stay = [*gifts.builds, *given]
            match.builds = (
                {seat: Build(name, seen=True) for seat in stay}
                if match.special.bonus else {}
            )  # fmt: skip
    for seat, gift in gifts.gifts.items():
        if seat in match.given or seat not in waiting or round < gift.round:
            continue
        state = game.shop(seat).state()
        if state[1 + PLAYER.index("level")] < gift.level:
            continue
        rng = random.Random(f"{match.seed} {seat} {gift.name}")
        if numbers := themed(state, _mind.engine, gift.name, rng, gift.whole):
            game.put(seat, FastShop(_mind.engine, numbers=numbers))
            match.given[seat] = gift
            going.before[seat] = len(going.kept)


def _suited(gifts: Gifts, seed: int, game: FastGame) -> Gifts:
    """Whoever never grows up gets spells, whatever the plan was."""
    cards = list(_mind.engine.catalog.values())
    heroes = {seat: cards[game.shop(seat).state()[0]].name for seat in gifts.seats}
    small = [seat for seat, hero in heroes.items() if hero in STAY_SMALL]
    if not small:
        return gifts
    given = {seat: spells(random.Random(f"{seed} {seat}")) for seat in small}
    going = {seat: name for seat, name in gifts.builds.items() if seat not in small}
    return replace(gifts, gifts=gifts.gifts | given, builds=going)


def _answers(asked: dict[str, list]) -> dict:
    found = {}
    for kind, questions in asked.items():
        keys, what = zip(*questions, strict=True)
        if kind in ("player", "champion"):
            seen, rows = zip(*what, strict=True)
            answers = _nets[kind].decide(Decisions.of(seen, rows))
            found |= dict(zip(keys, answers, strict=True))
        elif kind.startswith("place "):
            players, things = map(np.stack, zip(*(b for part in what for b in part)))
            layouts = _nets[kind.removeprefix("place ")].choose(players, things)
            cuts = np.cumsum([len(part) for part in what])[:-1]
            found |= dict(zip(keys, np.split(layouts, cuts), strict=True))
        else:
            judge = _nets[kind.removeprefix("judge ")]
            values = judge.values([one for part in what for one in part])
            cuts = np.cumsum([len(part) for part in what])[:-1]
            found |= dict(zip(keys, np.split(values, cuts), strict=True))
    return found


def _kept(going: _Going) -> Decisions:
    seats, seen, rows, chances = zip(*going.kept, strict=True)
    found = Decisions.of(seen, rows, chances)
    positions = found.positions
    places = going.match.places[list(seats)]
    for seat, before in going.before.items():  # it could not know what would come
        places[(np.array(seats) == seat) & (np.arange(len(seats)) < before)] = 0
    games = np.full(len(seats), going.match.seed)
    positions = Positions(
        positions.player, positions.things, positions.counts, places, games,
        positions.critic.astype(np.float32),
    )  # fmt: skip
    return Decisions(positions, found.options, found.counts, found.chances)


# Games to learn from


def few(positions: Positions, each: int, seed: int) -> np.ndarray:
    """Marks so many positions of each player in each game, by chance. All others say the
    same about how it ended, and a network that hears that often knows it by heart. Those
    that do not know how it ended are never marked."""
    order = np.random.default_rng(seed).permutation(len(positions))
    # A place tells who it was.
    players = positions.games * (SEATS + 1) + positions.places
    order = order[np.argsort(players[order], kind="stable")]
    _, counts = np.unique(players, return_counts=True)
    starts = np.cumsum(counts) - counts
    marked = np.zeros(len(positions), bool)
    marked[order[np.arange(len(order)) - np.repeat(starts, counts) < each]] = True
    return marked & (positions.places > 0)


def copying(seeds: Sequence[int], keep: float) -> tuple[Decisions | None, list[Match]]:
    """The trained player on every seat."""
    matches = [Match(seed, ["trained"] * SEATS) for seed in seeds]
    return play(matches, Record("trained", keep), LOOSE), matches


def _matches(
    seeds: Sequence[int], cast: Sequence[str], gifts_for: str | None = None,
    special: Special | None = None,
) -> list[Match]:
    """With `gifts_for`, some of these players get boards on the way or go for a build:
    that of a specialist, if they are to become one."""
    matches = [
        Match(seed, random.Random(seed).sample(list(cast), len(cast)), special=special)
        for seed in seeds
    ]
    for match in matches if gifts_for else ():
        seats = [n for n, side in enumerate(match.sides) if side == gifts_for]
        match.gifts = plan(match.seed, seats, special.name if special else "")
    return matches


def _counted(found: Decisions, matches: Sequence[Match]) -> Decisions:
    """With the places as they count for a specialist. Only for when nobody has to be told
    apart by the place any more, as two of a game may now have the same."""
    known = {
        (match.seed, place): new
        for match in matches if match.special and match.standing
        for place, new in specialist.counted(
            match.special, match.seed, match.places, match.built
        ).items()
    }  # fmt: skip
    positions = found.positions
    pairs = zip(positions.games.tolist(), positions.places.tolist(), strict=True)
    places = [known.get(pair, pair[1]) for pair in pairs]
    places = np.array(places, positions.places.dtype)
    return replace(found, positions=replace(positions, places=places))


def improving(
    seeds: Sequence[int], cast: Sequence[str], each: int | None = None,
    themes: bool = False, special: Special | None = None,
) -> tuple[Decisions | None, list[Match]]:
    """The player learns from its own search, against those of `cast` who do not. Only
    `each` decisions of a searcher know how its game ended, or all. With `themes`, some
    searchers get another board on the way, and one goes for a build. With `special`, how
    the games ended counts as it does for a specialist."""
    matches = _matches(seeds, cast, "searcher" if themes else None, special)
    found = play(matches, Record("searcher"), 0)
    if found and each is not None:
        found = found.ending(few(found.positions, each, seeds[0]))
    if found and special:
        found = _counted(found, matches)
    return found, matches


def quick(
    seeds: Sequence[int], cast: Sequence[str], each: int, loose: int = 0,
    themes: bool = False, special: Special | None = None,
) -> tuple[Decisions | None, list[Match]]:
    """Games without a search, for how they end: `each` decisions of a player."""
    matches = _matches(seeds, cast, "player" if themes else None, special)
    found = play(matches, Record("player"), loose)
    if found:
        found = found.take(np.flatnonzero(few(found.positions, each, seeds[0])))
        if special:
            found = _counted(found, matches)
    return found, matches
