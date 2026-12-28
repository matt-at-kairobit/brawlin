"""The large player (player.py) for games that are played with the server's messages.

    brain = Brain(catalog, "data/player.pt", "data/placer.pt")   # once: it is large
    policy = LargePolicy(catalog, rng, brain)                    # for each game
    move = policy.choose(state, legal_moves(state, catalog))

It makes a shop of the compiled engine from the state, asks the network there, and finds
the move among the legal ones. What the server never shows is remembered, like the spells
cast, or guessed from what it does show. If a real game holds something that the engine does not
know, the trained player decides. It does not search. The hero is the one with which the
player expects the best place. Needs numpy, torch and the engine.
See docs/player.md.
"""

import logging
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import shop_cards
from .catalog import CardParams
from .fast import Engine
from .fast_player import Mind, Turn
from .fast_shop import FastShop, SameLuckShop
from .fast_shop import moves as listed
from .fast_shop import state as numbers
from .game import playable
from .learned import KINDS, TRAINED, LearnedPolicy, shipped
from .moves import Move
from .placing import plain, seen
from .protocol import Zone
from .self_play import Decisions, best_kind
from .shop import OURS, Run, Shop, Stock, shop_from
from .shop_cards import casts_again
from .shop_replay import learn
from .state import GameState
from .tokens import about, tokens
from .value import Positions

log = logging.getLogger(__name__)

SHOPS = 32  # first shops that a hero is judged by
# In no game that our networks have learned from: these heroes are newer in the engine.
UNTRAINED = {
    "The Fates", "Mordred", "Mad Catter", "Mihri, King Lion", "Apocalypse", "The Sphinx",
}  # fmt: skip

END, PLAY = KINDS.index("end turn"), KINDS.index("play")


class Brain:
    """The networks, and the engine that shows them the shop."""

    def __init__(
        self, catalog: dict[int, CardParams], player: str | Path,
        placer: str | Path | None = None, device: str = "cpu",
    ):  # fmt: skip
        from .placing_net import Placer
        from .player import Player

        self.engine, self.stock = Engine(catalog), Stock(catalog)
        self.mind = Mind(self.engine, shipped(TRAINED))  # only for the list of options
        self.player = Player.load(player, self.engine, device)
        self.placer = Placer.load(placer, self.engine, device) if placer else None
        self.heroes = self._judged()

    def _judged(self) -> dict[int, float]:
        """The place that the player expects with each hero as a game starts, on average
        over some first shops. It learned that from its games, all with heroes by chance.
        Those that were in none are not here."""
        heroes = [hero for hero in playable(self.stock) if hero.name not in UNTRAINED]
        seen = []
        for hero in heroes:
            for seed in range(SHOPS):
                shop = FastShop(self.engine, hero, seed, hero.health)
                shop.next_round()
                seen.append(tokens(shop.state(), shop.shown(), self.engine))
        chances = self.player.chances(Positions.of(seen))
        places = chances @ np.arange(1, chances.shape[1] + 1)
        means = places.reshape(len(heroes), SHOPS).mean(axis=1).tolist()
        return {hero.uuid: mean for hero, mean in zip(heroes, means, strict=True)}

    def expected(self, hero: int) -> float:
        """The place to expect with a hero. One that it does not know counts as average."""
        return self.heroes.get(hero, sum(self.heroes.values()) / len(self.heroes))


class LargePolicy(LearnedPolicy):
    def __init__(
        self, catalog: dict[int, CardParams], rng: random.Random | None, brain: Brain
    ):
        super().__init__(catalog, rng, shipped(TRAINED))
        self.brain = brain
        self._run = Run()
        self._spells: list[CardParams] = []  # cast this round
        self._bought = 0
        self._had: set[str] = set()  # cards of ours as the round began
        self._ever: set[str] = set()  # spells cast in this game
        self.asked = self.failed = 0  # decisions, and those left to the trained player

    def _new_round(self, state: GameState) -> None:
        super()._new_round(state)
        self._spells, self._bought = [], 0
        self._had = {card.id for card in state.cards.values() if card.zone in OURS}
        run, cast = self._run, self._run.spells_cast
        run.offer_bonus = run.puffs = 0, 0
        run.monster_attack = 0
        try:  # what earlier fights gave to new characters shows in the first shop
            learn(run, shop_from(state, self.brain.stock, SameLuckShop, run=run))
        except Exception:
            log.warning("the engine cannot show this shop", exc_info=True)
        run.spells_cast = max(run.spells_cast, cast)

    def choose(self, state: GameState, moves: list[Move]) -> Move:
        if state.round != self._round:
            self._new_round(state)
            self._ending = False
        move = None
        if state.choice or not (self._ending or self._short(state)):
            try:
                move = self._asked(state, moves)
            except Exception:  # a real game can hold what the engine does not know
                log.warning("the engine cannot show this shop", exc_info=True)
            self.asked += 1
            if move is None:
                self.failed += 1
                move = super().choose(state, moves)  # which may be to end the turn
            elif move.kind == "end turn":
                self._ending = True
                move = self._end(state, moves)
        else:
            self._ending = True
            move = self._end(state, moves)
        if move.kind == "play":
            self._played[move.card.id] = set()
        elif move.kind == "cast":
            self._spells.append(self.catalog[move.card.template])
            self._ever.add(self._spells[-1].name)
            self._run.spells_cast += 1
        elif move.kind == "buy":
            self._bought += 1
            self._destine(state, self.catalog[move.card.template])
        return move

    def hero(self, moves: list[Move]) -> Move:
        """The best of the heroes on offer. Not to skip: that gives the tutorial's hero."""
        heroes = [move for move in moves if move.kind == "pick"]
        if not heroes:
            return self.rng.choice(moves)
        for move in heroes:
            place = self.brain.expected(move.card.template)
            log.info("hero %s: place %.2f", self.catalog[move.card.template].name, place)
        return min(heroes, key=lambda move: self.brain.expected(move.card.template))

    def _destine(self, state: GameState, bought: CardParams) -> None:
        """The Fates: whom the next shops will bring, as in `shop_cards.bought`."""
        if self._hero(state) != "The Fates" or bought.type != "Character":
            return
        shop = SimpleNamespace(run=self._run)
        shop_cards.destine(shop, bought)
        if "Royal" in bought.subtypes and bought.name != "Lonely Prince":
            frog = self.brain.stock.plain.get("Frog Prince")
            shop_cards.destine(shop, frog, instead_of="Lonely Prince")

    def _hero(self, state: GameState) -> str | None:
        hero = state.player and self.catalog.get(state.player.hero_template)
        return hero.name if hero else None

    def _shop(self, state: GameState) -> Shop:
        hero = self._hero(state)
        # Mask can become The Sphinx, for whom those cast before count too.
        known = hero in ("The Sphinx", "Mask")
        self._run.free_spells = set(self._ever) if known else set()
        if hero == "Mihri, King Lion" and state.hero:
            self._run.royals_upgraded = state.hero.counter
        used = any(not casts_again(spell) for spell in self._spells)
        shop = shop_from(state, self.brain.stock, SameLuckShop, used, self._run)
        shop.spells, shop.bought = list(self._spells), self._bought
        for item in shop.ours():
            if item.golden:
                shop_cards.fulfilled(shop, item.params)
        for item in shop.items.values():
            item.new = item.zone in OURS and item.id not in self._had
        return shop

    def _asked(self, state: GameState, moves: list[Move]) -> Move | None:
        """What the network likes best of what is legal."""
        brain, shop = self.brain, self._shop(state)
        table = FastShop(brain.engine, numbers=numbers(shop, brain.engine))
        found, _ = listed(shop)
        legal = {_key(move): move for move in moves}
        cards, rows, there = list(shop.items), [], []
        for n, option in enumerate(Turn(brain.mind).options(table)):
            kind, card, _ = option
            if kind == END:
                move = next((move for move in moves if move.kind == "end turn"), None)
            elif kind == PLAY and cards[card] in self._played:
                continue  # two cards could take each other's place forever
            else:
                number = Turn(brain.mind).take(table, n)
                move = legal.get(_key(found[number]))
            if move:
                rows.append(option)
                there.append(move)
        if len(there) < 2:
            return there[0] if there else None
        shown = tokens(table.state(), table.shown(), brain.engine)
        options = about(rows, shown)
        chances = brain.player.decide(Decisions.of([shown], [options]))[0]
        return there[best_kind(options, chances)]

    def _end(self, state: GameState, moves: list[Move]) -> Move:
        board = self._characters(state.board)
        new = self._places.keys() != {card.id for card in board}
        if self.brain.placer and new and len(board) > 1:
            try:
                self._places = self._placed(state)
            except Exception:
                log.warning("the engine cannot show this board", exc_info=True)
        return super()._end(state, moves)

    def _placed(self, state: GameState) -> dict[str, int]:
        """Where everyone is to stand, by the network."""
        brain, shop = self.brain, self._shop(state)
        table = FastShop(brain.engine, numbers=numbers(shop, brain.engine))
        layout = brain.placer.best(*seen(plain(table)[0]))
        board = [id for id, item in shop.items.items() if item.zone == Zone.CHARACTER]
        return {board[who]: slot for slot, who in enumerate(layout.tolist()) if who >= 0}


def _key(move: Move) -> tuple:
    card, target = (one.id if one else None for one in (move.card, move.target))
    return move.kind, card, move.zone, move.slot, target
