"""Bots that play a game to the end, each with its own way to choose a move."""

import contextlib
import logging
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, sleep
from typing import Callable

from . import protocol
from .catalog import CardParams
from .client import GameClient, Refused
from .moves import Move, legal_moves, moves_in
from .policy import ShopPolicy
from .protocol import Message
from .royals import RoyalsPolicy
from .state import GameState, Phase

log = logging.getLogger(__name__)

SETTLE = 0.3  # the server's answer is complete after this much silence
ANSWER_TIMEOUT = 3.0  # must be well over transport.PING_INTERVAL
PHASE_TIMEOUT = 180.0  # longest wait for a fight to finish
GAME_TIMEOUT = 3600.0  # no game takes this long
REJOIN_DELAYS = (2.0, 10.0, 30.0)  # one try after each, for the whole game
LISTEN = 0.1  # how often to look after the connection while thinking
TIMED_PACE = 1.0  # seconds from one move to the next when the turn has a timer
SPARE = 3.0  # seconds before the timer runs out in which we do nothing more
MOVES_PER_TURN = 25  # locking and repositioning are free, so turns need an end


class Stuck(RuntimeError):
    """The server stopped answering, or the game reached a dead end."""


class NotPractice(RuntimeError):
    """Another person is in this game, so the bot must not play it."""


class RandomBot:
    strategy = "random"
    files: tuple[str, ...] = ()  # besides those every bot depends on
    moves_per_turn = MOVES_PER_TURN

    @classmethod
    def prepare(cls) -> None:
        """Load what it needs, so that anything missing shows before a game starts."""

    def __init__(
        self,
        game: GameClient,
        catalog: dict[int, CardParams],
        rng: random.Random | None = None,
        settle: float = SETTLE,
        answer_timeout: float = ANSWER_TIMEOUT,
        phase_timeout: float = PHASE_TIMEOUT,
        pace: float = 0.0,  # shortest time from one move to the next
        game_timeout: float = GAME_TIMEOUT,
        rejoin_delays: tuple[float, ...] = REJOIN_DELAYS,
        timed_pace: float = TIMED_PACE,  # instead of `pace` when there is a turn timer
        spare: float = SPARE,
        pause: float = 0.0,  # before the first move of a round
        people: bool = False,  # whether to play when there are other people
    ):
        self.game, self.catalog = game, catalog
        self.rng = rng or random.Random()
        self.state = GameState()
        self.unanswered: list[Move] = []  # the server ignored these
        self._settle, self._answer_timeout = settle, answer_timeout
        self._phase_timeout = phase_timeout
        self._pace, self._timed_pace = pace, timed_pace
        self._spare, self._pause, self._people = spare, pause, people
        self._opened = 0.0  # when this shop did
        self._ends: float | None = None  # when the timer runs out, if there is one
        self._timed = 0  # the round that this is about
        self._finished = 0  # the last round in which we wait for the timer
        self._deadline = perf_counter() + game_timeout
        self._rejoin_delays = list(rejoin_delays)
        self._moves_this_turn = 0
        self._round = 0
        self._applied = 0  # messages taken in so far

    def play(self) -> int:
        """Play to the end, leave, and return the placement."""
        try:
            while self.state.phase is not Phase.OVER:
                try:
                    self._step()
                except ConnectionError as error:
                    self._rejoin(error)
        except (Stuck, KeyboardInterrupt):
            self._leave()  # rather than keep a seat nobody is playing
            raise
        self._record("game over")
        self._leave()  # how the client leaves the results
        log.info("game over, placement %s", self.state.placement)
        return self.state.placement

    def _step(self) -> None:
        """Wait until it is our turn, and make one move."""
        self._wait_for_turn()
        if self.state.phase is Phase.OVER:
            return
        if self.state.round < self._round:
            raise Stuck("rejoined a different game")
        if self.state.round != self._round:
            self._round, self._moves_this_turn = self.state.round, 0
            self._record("turn start")
        self._check_practice()
        if self._opened + self._pause > perf_counter():
            self._listen_until(lambda: self._opened + self._pause)
            return  # to look again
        move = self.choose()
        if move is None:
            return
        self._moves_this_turn += 1
        if move.kind == "end turn":
            self._record("turn end")
        if move.kind == "end turn" and self._ends is not None:
            # The round ends for everyone at once, when the time is up.
            log.info("round %d: done, waiting for the timer", self.state.round)
            self.game.journal.write("move", kind=move.kind, move="wait for the timer")
            self._finished = self.state.round
            return
        self._do(move)

    def _leave(self) -> None:
        with contextlib.suppress(ConnectionError):  # then we have left already
            self.game.send(protocol.concede())

    def _rejoin(self, error: ConnectionError) -> None:
        """Get back into the game after losing the connection, or raise."""
        with contextlib.suppress(ConnectionError):
            self._listen(0)  # what arrived before the connection was lost
        while self.state.phase is not Phase.OVER:
            if not self._rejoin_delays:
                raise error
            delay = self._rejoin_delays.pop(0)
            log.warning("connection lost (%s), rejoining in %g s", error, delay)
            self.game.journal.write("rejoin", reason=str(error), delay=delay)
            sleep(delay)
            try:
                self.game.reconnect()
            except Refused:
                raise  # the server is there and does not want us: do not insist
            except OSError as failure:
                error = failure
            else:
                self.state = GameState()  # the server sends everything again
                return

    def choose(self) -> Move | None:
        """None if things changed too much meanwhile to make any move."""
        moves = legal_moves(self.state, self.catalog)
        if not moves:
            raise Stuck("no legal move")
        ending = [move for move in moves if move.kind == "end turn"]
        if ending and self._moves_left() <= 0:
            moves = ending
        elif ending and self.unanswered:
            ignored = {move.commands for move in self.unanswered}
            moves = [move for move in moves if move.commands not in ignored]
        return self._pick(moves)

    def _most_moves(self) -> int:
        return self.moves_per_turn

    def _moves_left(self) -> int:
        """In this turn: what is allowed, and what there is time for."""
        left = self._most_moves() - self._moves_this_turn
        if self._ends is not None:
            time = self._ends - self._spare - perf_counter()
            left = min(left, int(time / max(self._timed_pace, 0.001)))
        return max(left, 0)

    def _pick(self, moves: list[Move]) -> Move:
        # Pick the kind first: there are far more ways to reposition than to buy.
        kind = self.rng.choice(sorted({move.kind for move in moves}))
        return self.rng.choice([move for move in moves if move.kind == kind])

    def _check_practice(self) -> None:
        """Practice opponents are called bot-1 to bot-7; people are not."""
        if self._people:
            return
        people = [p for p in self.state.players if not p.startswith("bot-")]
        if len(people) > 1:
            raise NotPractice("another person is in this game")

    def _record(self, moment: str) -> None:
        self.game.journal.state(self.state, moment, self._applied)

    def _do(self, move: Move) -> None:
        text, journal = self.describe(move), self.game.journal
        log.info("round %d: %s", self.state.round, text)
        journal.write("move", kind=move.kind, move=text)
        choosing = self.state.phase is Phase.HERO
        sent = perf_counter()
        for command in move.commands:
            self.game.send(command)
        while not (answered := self._listen(self._answer_timeout)):
            # Silence only means "ignored" while the connection works. If not,
            # wait for it to recover, or for poll() to say that it is lost.
            if not self.game.undelivered:
                break
        if choosing:
            answered = self._wait_for_the_others(sent)
        answered |= self._listen_until(lambda: sent + self._distance())
        if answered:
            return
        log.warning("no answer to: %s", text)
        journal.write("move", kind=move.kind, move=text, ignored=True)
        if move.kind == "end turn" or self.state.choice:
            raise Stuck(f"no answer to: {text}")
        self.unanswered.append(move)

    def _wait_for_the_others(self, since: float) -> bool:
        """With people the server says nothing until everyone has a hero."""
        while self.state.phase is Phase.HERO:
            if perf_counter() >= since + self._phase_timeout:
                return False
            self._listen(1.0)
        return True

    def _wait_for_turn(self) -> None:
        """Until there is something to decide, or the game is over."""
        # With a timer, what is left of it comes before the fight.
        deadline = max(perf_counter(), self._ends or 0) + self._phase_timeout
        while not self._can_act():
            if self.state.phase is Phase.OVER:
                return
            if perf_counter() >= deadline:
                raise Stuck(f"nothing to do for too long in phase {self.state.phase}")
            self._listen(1.0)

    def _can_act(self) -> bool:
        if self.state.choice is not None:
            return True
        waiting = self._finished == self.state.round and self._ends is not None
        return self.state.phase is Phase.SHOP and not waiting

    def _take(self, message: Message) -> None:
        self.state.apply(message)
        self._applied += 1
        now = perf_counter()
        if message.name == "EnterShopPhase":
            self._opened = now
            if self._timed != self.state.round:
                self._ends = None
        elif message.name == "UpdateTurnTimer" and message["enabled"]:
            ends = now + message["seconds"]
            if self._ends is not None and self._timed == self.state.round:
                ends = min(ends, self._ends)  # after rejoining, trust the shorter one
            self._ends, self._timed = ends, self.state.round

    def _distance(self) -> float:
        """The shortest time from one move to the next."""
        return self._pace if self._ends is None else self._timed_pace

    def _listen_until(self, moment: Callable[[], float]) -> bool:
        """The moment can change with what we hear."""
        heard = False
        while (left := moment() - perf_counter()) > 0:
            heard |= self._listen(left)
        return heard

    def _listen(self, timeout: float) -> bool:
        """Take in messages until they pause; False if none came at all."""
        heard = False
        messages = self.game.poll(timeout)
        while messages:
            heard = True
            for message in messages:
                self._take(message)
            if perf_counter() >= self._deadline:
                break
            messages = self.game.poll(self._settle)
        if perf_counter() >= self._deadline and self.state.phase is not Phase.OVER:
            raise Stuck("the game is taking too long")
        return heard

    def describe(self, move: Move) -> str:
        def name(card):
            known = self.catalog.get(card.template)
            return known.name if known else f"#{card.template}"

        text = move.kind
        if move.card:
            text += f" {name(move.card)}"
        if move.zone is not None:
            text += f" to {move.zone.name.lower()} slot {move.slot}"
        if move.target:
            text += f" {'replacing' if move.kind == 'pick' else 'on'} {name(move.target)}"
        return text


class ShopBot(RandomBot):
    """Spends its gold by ShopPolicy. Heroes and positions are still not chosen well."""

    strategy = "shop"
    policy_type = ShopPolicy

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self.policy = self._policy()

    def _policy(self) -> ShopPolicy:
        return self.policy_type(self.catalog, self.rng)

    def _most_moves(self) -> int:
        """As many as a turn timer usually has time for, also in Practice, without one."""
        return moves_in(self.state.round)

    def _pick(self, moves: list[Move]) -> Move:
        self.state.moves_left = self._moves_left()
        return self.policy.choose(self.state, moves)


class RoyalsBot(ShopBot):
    """Goes for upgraded Royals with King Arthur, once it has a reason to."""

    strategy = "royals"
    policy_type = RoyalsPolicy
    files = ("royals.py",)


class TrainedBot(ShopBot):
    """Learned from recorded games and then from playing itself. Needs numpy."""

    strategy = "trained"
    files = ("learned.py", "trained.npz")

    @classmethod
    def prepare(cls) -> None:
        from .learned import TRAINED, shipped

        shipped(TRAINED)

    def _policy(self) -> ShopPolicy:
        from .learned import TRAINED, LearnedPolicy, shipped

        return LearnedPolicy(self.catalog, self.rng, shipped(TRAINED))

    def _pick(self, moves: list[Move]) -> Move:
        if self.state.phase is not Phase.SHOP:
            # A hero, by chance. Who skips gets Iggy, the hero of the tutorial.
            heroes = [move for move in moves if move.kind == "pick"]
            return self.rng.choice(heroes or moves)
        return super()._pick(moves)


class AheadBot(TrainedBot):
    """The trained player, but it tries its best ideas in the engine first."""

    strategy = "ahead"
    files = ("ahead.py", "judge.npz", "learned.py", "rivals.json.gz", "trained.npz")

    @classmethod
    def prepare(cls) -> None:
        from .ahead import RIVALS, judge

        super().prepare()
        judge()
        RIVALS.stat()

    def _policy(self) -> ShopPolicy:
        from .ahead import LookAhead

        return LookAhead(self.catalog, self.rng)

    def _pick(self, moves: list[Move]) -> Move | None:
        """It thinks for seconds, and the connection needs care more often than that."""
        messages = []
        try:
            with ThreadPoolExecutor(1) as pool:
                thought = pool.submit(super()._pick, moves)
                while not thought.done():
                    messages += self.game.poll(LISTEN)
        finally:
            for message in messages:  # not before: it was thinking about this state
                self._take(message)
        move = thought.result()
        if messages and move not in legal_moves(self.state, self.catalog):
            return None
        return move


class LargeBot(TrainedBot):
    """The large network, and another one that places the characters. Needs torch."""

    strategy = "player"
    code = "large.py", "learned.py", "trained.npz", "tokens.py", "shop.py", "shop_cards.py"
    files = code
    brain = None
    networks: tuple = ()  # the catalog, and the files of both

    @classmethod
    def using(cls, catalog, player, placer=None) -> type["LargeBot"]:
        """The bot with these networks, which `prepare` reads."""
        files = *cls.code, *(str(Path(f).resolve()) for f in (player, placer) if f)
        networks = {"networks": (catalog, player, placer), "files": files}
        return type(cls.__name__, (cls,), networks)

    @classmethod
    def prepare(cls) -> None:
        from .large import Brain

        super().prepare()
        cls.brain = Brain(*cls.networks)

    def _policy(self) -> ShopPolicy:
        from .large import LargePolicy

        if not self.brain:
            self.prepare()
        return LargePolicy(self.catalog, self.rng, self.brain)

    def _pick(self, moves: list[Move]) -> Move:
        if self.state.phase is not Phase.SHOP:
            return self.policy.hero(moves)
        return super()._pick(moves)


BOTS = {
    bot.strategy: bot
    for bot in (ShopBot, RoyalsBot, TrainedBot, AheadBot, LargeBot, RandomBot)
}
