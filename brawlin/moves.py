"""Every legal move in the current state.

The server marks which cards can be used (Card.movable), which targets a spell
accepts, and which cards complete a triple, so most rules are its own.
"""

from dataclasses import dataclass

from . import protocol
from .catalog import CardParams
from .protocol import Card, Zone
from .state import GameState, Phase

BOARD_SLOTS = range(7)
HAND_SLOTS = range(4)
ROLL_COST = 1


def moves_in(round: int) -> int:
    """How many moves the time of a round is enough for in a game with a turn timer, at
    one each second: see docs/game.md."""
    return min(25 + 10 * max(round, 1), 90)


@dataclass(frozen=True)
class Move:
    kind: str  # buy, cast, sell, play, reposition, roll, lock, end turn, pick, skip
    commands: tuple[bytes, ...]
    card: Card | None = None
    zone: Zone | None = None
    slot: int | None = None
    target: Card | None = None  # what a spell is cast on, or a treasure replaced


def legal_moves(state: GameState, catalog: dict[int, CardParams]) -> list[Move]:
    if state.choice:
        return list(_choices(state))
    if state.phase is not Phase.SHOP:
        return []
    moves = [Move("end turn", (protocol.brawl(),))]
    moves.append(Move("lock", (protocol.lock(not state.shop_locked),)))
    if state.gold >= ROLL_COST:
        moves.append(Move("roll", (protocol.roll(),)))
    for card in state.cards.values():
        if not card.movable:
            continue
        known = catalog.get(card.template)
        if known and known.type == "Spell":
            moves += _casts(state, card)
        elif card.zone == Zone.SHOP:
            moves += _buys(state, card)
        elif card.zone in (Zone.CHARACTER, Zone.HAND):
            moves.append(Move("sell", (protocol.sell_card(card.id),), card))
            moves += _placements(state, card)
    return moves


def _choices(state: GameState):
    choice = state.choice
    for card in choice.cards:
        select = protocol.select_choice(card.id)
        for old in choice.replaceable or (None,):
            replaced = old.id if old else protocol.NO_GUID
            confirm = protocol.confirm_choice(card.id, replaced)
            yield Move("pick", (select, confirm), card, target=old)
    if choice.can_skip:
        yield Move("skip", (protocol.skip_choice(),))


def _casts(state: GameState, card: Card):
    if card.valid_targets is None:
        yield Move("cast", (protocol.cast_spell(card.id),), card)
        return
    for guid in card.valid_targets:
        command = protocol.cast_spell(card.id, guid)
        yield Move("cast", (command,), card, target=state.find(guid))


def _buys(state: GameState, card: Card):
    board, hand = state.board, state.hand
    room = len(board) < len(BOARD_SLOTS) or len(hand) < len(HAND_SLOTS)
    # Whatever is in the way is pushed to a free slot. With no room at all, a card
    # that completes a triple still fits: the three merge at once.
    if room or card.makes_triple:
        for slot in BOARD_SLOTS:
            yield _move("buy", card, Zone.CHARACTER, slot)
        for slot in HAND_SLOTS:
            yield _move("buy", card, Zone.HAND, slot)


def _placements(state: GameState, card: Card):
    hand = state.hand
    for zone, slots in ((Zone.CHARACTER, BOARD_SLOTS), (Zone.HAND, HAND_SLOTS)):
        for slot in slots:
            if (zone, slot) != (card.zone, card.slot):
                if card.zone != zone == Zone.HAND and slot in hand:
                    continue  # refused: the server puts the card back
                kind = "play" if card.zone != zone == Zone.CHARACTER else "reposition"
                yield _move(kind, card, zone, slot)


def _move(kind: str, card: Card, zone: Zone, slot: int) -> Move:
    return Move(kind, (protocol.move_card(card.id, zone, slot),), card, zone, slot)
