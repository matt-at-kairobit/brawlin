"""A bot that plays random legal moves until the game is over."""

import logging
import random
from time import perf_counter

from . import protocol
from .catalog import CardParams
from .client import GameClient
from .moves import Move, legal_moves
from .state import GameState, Phase

log = logging.getLogger(__name__)

SETTLE = 0.3  # the server's answer is complete after this much silence
ANSWER_TIMEOUT = 3.0
PHASE_TIMEOUT = 180.0  # longest wait for a fight to finish
MOVES_PER_TURN = 25  # locking and repositioning are free, so turns need an end


class Stuck(RuntimeError):
    """The server stopped answering, or the game reached a dead end."""


class RandomBot:
    def __init__(
        self,
        game: GameClient,
        catalog: dict[int, CardParams],
        rng: random.Random | None = None,
        settle: float = SETTLE,
        answer_timeout: float = ANSWER_TIMEOUT,
        phase_timeout: float = PHASE_TIMEOUT,
    ):
        self.game, self.catalog = game, catalog
        self.rng = rng or random.Random()
        self.state = GameState()
        self.unanswered: list[Move] = []  # the server ignored these
        self._settle, self._answer_timeout = settle, answer_timeout
        self._phase_timeout = phase_timeout
        self._moves_this_turn = 0
        self._round = 0

    def play(self) -> int:
        """Play to the end, leave, and return the placement."""
        while self.state.phase is not Phase.OVER:
            self._wait_for_turn()
            if self.state.phase is Phase.OVER:
                break
            if self.state.round != self._round:
                self._round, self._moves_this_turn = self.state.round, 0
            move = self.choose()
            self._moves_this_turn += 1
            self._do(move)
        self.game.send(protocol.concede())  # how the client leaves the results
        log.info("game over, placement %s", self.state.placement)
        return self.state.placement

    def choose(self) -> Move:
        moves = legal_moves(self.state, self.catalog)
        if not moves:
            raise Stuck("no legal move")
        # Pick the kind first: there are far more ways to reposition than to buy.
        kinds = sorted({move.kind for move in moves})
        if "end turn" in kinds:
            if self._moves_this_turn >= MOVES_PER_TURN:
                kinds = ["end turn"]
            elif self.unanswered and len(kinds) > 1:
                ignored = {move.commands for move in self.unanswered}
                moves = [move for move in moves if move.commands not in ignored]
                kinds = sorted({move.kind for move in moves})
        kind = self.rng.choice(kinds)
        return self.rng.choice([move for move in moves if move.kind == kind])

    def _do(self, move: Move) -> None:
        log.info("round %d: %s", self.state.round, self.describe(move))
        for command in move.commands:
            self.game.send(command)
        if self._listen(self._answer_timeout):
            return
        log.warning("no answer to: %s", self.describe(move))
        if move.kind == "end turn" or self.state.choice:
            raise Stuck(f"no answer to: {self.describe(move)}")
        self.unanswered.append(move)

    def _wait_for_turn(self) -> None:
        """Until there is something to decide, or the game is over."""
        deadline = perf_counter() + self._phase_timeout
        while not self._can_act():
            if self.state.phase is Phase.OVER:
                return
            if perf_counter() >= deadline:
                raise Stuck(f"nothing to do for too long in phase {self.state.phase}")
            self._listen(1.0)

    def _can_act(self) -> bool:
        return self.state.choice is not None or self.state.phase is Phase.SHOP

    def _listen(self, timeout: float) -> bool:
        """Take in messages until they pause; False if none came at all."""
        heard = False
        messages = self.game.poll(timeout)
        while messages:
            heard = True
            for message in messages:
                self.state.apply(message)
            messages = self.game.poll(self._settle)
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
