import random
import time
import unittest

from brawlin import protocol
from brawlin.bot import RandomBot, Stuck
from brawlin.client import GameClient
from brawlin.moves import legal_moves
from brawlin.protocol import NO_GUID, Zone
from brawlin.state import GameState
from tests.fake_game import CATALOG, FakeGame
from tests.fake_server import FakeServer
from tests.test_state import card, create, discover, gold, message, shop_phase


def after(*messages):
    state = GameState()
    for item in messages:
        state.apply(item)
    return state


def moves(state, kind):
    return [move for move in legal_moves(state, CATALOG) if move.kind == kind]


class LegalMovesTest(unittest.TestCase):
    def test_nothing_to_do_outside_the_shop(self):
        self.assertEqual(legal_moves(GameState(), CATALOG), [])
        fight = message("EnterBrawlPhase", first=None, second=None)
        self.assertEqual(legal_moves(after(shop_phase(), fight), CATALOG), [])

    def test_only_cards_the_server_allows(self):
        g1, g2 = "11" * 16, "22" * 16
        state = after(shop_phase(), create(g1, slot=0), create(g2, slot=1, movable=False))
        self.assertEqual({m.card.id for m in moves(state, "buy")}, {g1})
        self.assertEqual(len(moves(state, "buy")), 11)

    def test_roll_needs_gold(self):
        self.assertTrue(moves(after(shop_phase()), "roll"))
        self.assertFalse(moves(after(shop_phase(), gold(-5)), "roll"))

    def test_full_table_only_takes_triples(self):
        table = [create(f"{n:032x}", Zone.CHARACTER, n) for n in range(7)]
        table += [create(f"{n:032x}", Zone.HAND, n - 7) for n in range(7, 11)]
        plain = after(shop_phase(), *table, create("aa" * 16))
        self.assertEqual(moves(plain, "buy"), [])
        triple = after(shop_phase(), *table, create("aa" * 16, makes_triple=True))
        # Our player once dropped one on a full board, and the server took it.
        zones = {m.zone for m in moves(triple, "buy")}
        self.assertEqual(zones, {Zone.CHARACTER, Zone.HAND})

    def test_board_cards_only_go_to_free_hand_slots(self):
        mine, other = "aa" * 16, "bb" * 16
        table = create(mine, Zone.CHARACTER, 0), create(other, Zone.HAND, 2)
        state = after(shop_phase(), *table)
        goals = {
            (m.zone, m.slot)
            for m in legal_moves(state, CATALOG)
            if m.zone is not None and m.card.id == mine
        }
        board = {(Zone.CHARACTER, slot) for slot in range(1, 7)}
        self.assertEqual(goals, board | {(Zone.HAND, slot) for slot in (0, 1, 3)})

    def test_spell_targets(self):
        spell, pig = "aa" * 16, "bb" * 16

        def casts(targets):
            state = after(
                shop_phase(),
                create(pig, Zone.CHARACTER),
                create(spell, slot=5, template=10, valid_targets=targets),
            )
            self.assertFalse([m for m in moves(state, "buy")])
            return [m.commands for m in moves(state, "cast")]

        self.assertEqual(casts(None), [(protocol.cast_spell(spell),)])
        self.assertEqual(casts([]), [])
        self.assertEqual(casts([pig]), [(protocol.cast_spell(spell, pig),)])

    def test_choices(self):
        new, old = card("aa" * 16), [card("bb" * 16), card("cc" * 16)]
        state = after(shop_phase(), discover(new))
        self.assertEqual({m.kind for m in legal_moves(state, CATALOG)}, {"pick", "skip"})
        (pick,) = moves(state, "pick")
        self.assertEqual(pick.commands[1], protocol.confirm_choice(new.id, NO_GUID))
        state = after(shop_phase(), discover(new, replace=old))
        self.assertEqual([m.target for m in moves(state, "pick")], old)


class Restless(RandomBot):
    """Never ends a turn by itself."""

    moves_per_turn = 1000

    def _pick(self, moves):
        return super()._pick([m for m in moves if m.kind != "end turn"] or moves)


class BotTest(unittest.TestCase):
    """Whole games against the simulated one, over real sockets."""

    def play(self, game, seed=0, loss=0.0, drop=None, kind=RandomBot, **timing):
        timing = {"settle": 0.03, "answer_timeout": 1.0, "phase_timeout": 2.0} | timing
        with FakeServer("t", game=game, loss=loss, drop=drop) as server:
            with GameClient("127.0.0.1", server.port, "t") as client:
                bot = kind(client, CATALOG, random.Random(seed), **timing)
                try:
                    placement = bot.play()
                finally:
                    self.assertEqual(client.errors, [])
            time.sleep(0.05)
        self.assertEqual(server.problems, [])
        return bot, placement

    def test_plays_whole_games_without_an_illegal_move(self):
        seen = set()
        for seed in range(3):
            with self.subTest(seed=seed):
                game = FakeGame(rounds=8, seed=seed)
                bot, placement = self.play(game, seed)
                self.assertEqual(placement, 4)
                self.assertEqual(game.illegal, [])
                self.assertEqual(bot.unanswered, [])
                self.assertTrue(game.left)
                seen |= game.kinds
        everything = {*protocol.CLIENT_COMMANDS, "skip", "replace"}
        self.assertEqual(seen, everything)

    def test_plays_through_a_bad_network(self):
        game = FakeGame(rounds=3, seed=9)
        self.play(game, 9, loss=0.1, settle=0.25, answer_timeout=5.0)
        self.assertEqual(game.illegal, [])
        self.assertTrue(game.left)

    def test_moves_the_server_ignores_are_not_repeated_forever(self):
        game = FakeGame(rounds=2, seed=3, ignore=("Lock",))
        bot, _ = self.play(game, 3, answer_timeout=0.2)
        self.assertTrue(game.left)
        self.assertTrue(all(move.kind == "lock" for move in bot.unanswered))

    def test_with_a_turn_timer_it_fills_the_time_and_stops_before_the_end(self):
        clock = {"timed_pace": 0.05, "spare": 0.5, "pause": 0.3, "phase_timeout": 0.8}
        for seed in range(2):
            game = FakeGame(rounds=4, seed=seed, timer=2, fight=0.4, opponent="Ann")
            clock |= {"kind": Restless, "people": True, "pace": 9.0}  # not this pace
            bot, placement = self.play(game, seed, **clock)
            self.assertEqual((placement, game.illegal), (4, []))
            self.assertNotIn("Brawl", game.kinds)  # it waits for the timer instead
            lefts = {n: [s for r, s in game.asked if r == n] for n in range(1, 5)}
            for left in lefts.values():
                self.assertLessEqual(max(left), 1.75)  # the last fight may still show
                self.assertGreater(min(left), 0.4)
                self.assertLess(min(left), 0.8)
            self.assertEqual(bot.unanswered, [])

    def test_a_timer_that_is_too_short_for_anything(self):
        game = FakeGame(rounds=3, seed=1, timer=1, opponent="Ann")
        clock = {"timed_pace": 0.2, "spare": 3.0, "people": True}
        _, placement = self.play(game, 1, **clock)
        self.assertEqual((placement, game.illegal), (4, []))

    def test_a_turn_cut_off_in_the_middle(self):
        """The clock is wrong, so the server ends turns while the bot is busy."""
        game = FakeGame(rounds=4, seed=2, timer=1, fight=0.3, opponent="Ann")
        clock = {"timed_pace": 0.02, "spare": -30.0, "answer_timeout": 0.3}
        _, placement = self.play(game, 2, people=True, kind=Restless, **clock)
        self.assertEqual(placement, 4)
        self.assertLessEqual(len(game.illegal), 4)  # at most the last of each turn

    def test_after_rejoining_it_keeps_the_old_end_of_the_turn(self):
        count = 0

        def drop(command):
            nonlocal count
            count += 1
            return "close" if count == 8 else None

        game = FakeGame(rounds=2, seed=3, timer=2, opponent="Ann")
        clock = {"timed_pace": 0.1, "spare": 0.5, "rejoin_delays": (0.3,)}
        clock |= {"kind": Restless, "people": True, "drop": drop}
        _, placement = self.play(game, 3, **clock)
        self.assertGreater(count, 8)
        self.assertEqual((placement, game.illegal), (4, []))
        self.assertGreater(min(left for _, left in game.asked), 0.35)

    def test_waits_until_the_others_have_a_hero(self):
        game = FakeGame(rounds=2, seed=3, others=1.0)
        bot, placement = self.play(game, 3, answer_timeout=0.2)
        self.assertEqual((placement, game.illegal, bot.unanswered), (4, [], []))

    def test_does_not_wait_for_the_others_forever(self):
        game = FakeGame(seed=3, others=60.0)
        with self.assertRaisesRegex(Stuck, "pick"):
            self.play(game, 3, answer_timeout=0.2, phase_timeout=1.0)
        self.assertTrue(game.left)

    def test_stops_when_the_turn_cannot_end(self):
        with self.assertRaisesRegex(Stuck, "end turn"):
            self.play(FakeGame(ignore=("Brawl",)), answer_timeout=0.2)
