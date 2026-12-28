import random
import unittest
from unittest import mock

from brawlin.bot import BOTS, RoyalsBot
from brawlin.client import GameClient
from brawlin.evaluate import Evaluator
from brawlin.moves import legal_moves
from brawlin.policy import ShopPolicy
from brawlin.positions import arrange
from brawlin.protocol import Zone
from brawlin.royals import GROWS, GROWTH_SHARE, RoyalsEvaluator, RoyalsPolicy
from tests import fake_game
from tests.fake_game import FakeGame
from tests.fake_server import FakeServer
from tests.test_evaluate import params
from tests.test_state import card, discover, gold, shop_phase

ROYAL = {"tribes": ["Good", "Royal"]}
CATALOG = {
    p.uuid: p
    for p in (
        params(1, "Prince", 3, 5, 5, **ROYAL),
        params(2, "Prince", 3, 10, 10, golden=True, **ROYAL),
        params(3, "Pig", 3, 5, 5, tribes=["Good", "Animal"]),
        params(4, "Pig", 3, 10, 10, golden=True, tribes=["Good", "Animal"]),
        params(5, "King Arthur", 4, 5, 5, "Grow.", **ROYAL),
        params(6, "King Arthur", 4, 10, 10, "Grow.", golden=True, **ROYAL),
        params(7, "Court Wizard", 4, 4, 2, tribes=["Good", "Mage"], keywords=["Ranged"]),
        params(8, "Archer", 4, 4, 2, tribes=["Dwarf"], keywords=["Ranged"]),
        params(9, "Giant", 6, 25, 25, tribes=["Giant"]),
        params(10, "Darkwood Creeper", 3, 0, 3, "Odd."),
        params(11, "Darkwood Creeper", 3, 0, 6, "Odd.", golden=True),
        params(24, "Ivory Owl", 4, 0, 0, "Odd.", "Treasure"),
        params(20, "Sky Castle", 4, 0, 0, "Odd.", "Treasure"),
        params(21, "Crown", 4, 0, 0, "Your characters have +5/+5.", "Treasure"),
        params(22, "Sword of Fire and Ice", 4, 0, 0, "Odd.", "Treasure"),
        params(23, "Hat", 4, 0, 0, "Odd.", "Treasure"),
        params(30, "Kiss", 3, 0, 0, "Choose a character. Transform it into a random "
               "character that is one level higher.", "Spell"),
        params(31, "Palm", 4, 0, 0, "Give a character +4 Attack permanently.", "Spell"),
    )
}  # fmt: skip
BOARD, HAND, SHOP = Zone.CHARACTER, Zone.HAND, Zone.SHOP


def table(board=(), hand=(), shop=(), money=5, number=8):
    """A shop turn; each card is a template, or one with changes."""
    from brawlin.state import GameState

    state = GameState()
    state.apply(shop_phase(number))
    state.apply(gold(money - state.gold))
    for zone, cards in ((BOARD, board), (HAND, hand), (SHOP, shop)):
        for slot, item in enumerate(cards):
            template, changes = item if isinstance(item, tuple) else (item, {})
            known = CATALOG[template]
            stats = {"attack": known.attack, "health": known.health}
            stats["golden"] = known.golden
            guid = f"{int(zone):02x}{slot:02x}".ljust(32, "0")
            new = card(guid, zone, slot, template=template, **(stats | changes))
            state.cards[new.id] = new
    return state


class EvaluatorTest(unittest.TestCase):
    def setUp(self):
        self.rate, self.plain = RoyalsEvaluator(CATALOG), Evaluator(CATALOG)

    def board(self, *templates):
        return self.rate.board(table(templates).board.values())

    def test_arthur_is_worth_more_with_upgraded_royals(self):
        def arthur(*others):
            return self.board(5, *others) - self.board(*others)

        self.assertGreater(arthur(2, 2), arthur(2) + 1)
        self.assertGreater(arthur(2, 2, 2), arthur(2, 2) + 1)
        self.assertAlmostEqual(arthur(4, 4), arthur())  # upgraded, but not Royals
        self.assertAlmostEqual(arthur(1, 1), arthur())  # Royals, but not upgraded
        self.assertGreater(arthur(2), 0)

    def test_bonuses_to_come_count_more_early(self):
        self.rate.ahead = 5
        early = self.board(5, 2, 2)
        self.rate.ahead = 1
        self.assertGreater(early, self.board(5, 2, 2) + 10)

    def test_cards_that_make_the_board_grow(self):
        def points(template):
            return self.rate.character(self.rate.unit(table([template]).board[0]))

        # Late there is little time left to grow, so it is judged like any other card.
        plain = self.plain.character(self.plain.unit(table([10]).board[0]))
        self.assertAlmostEqual(points(10), plain)
        self.rate.ahead = 10
        self.assertAlmostEqual(points(10), GROWTH_SHARE * 10 * GROWS["Darkwood Creeper"])
        self.assertAlmostEqual(points(11), 2 * points(10))
        state = table([1, 1])
        owl, hat = card("aa" * 16, template=24), card("bb" * 16, template=23)
        self.assertAlmostEqual(
            self.rate.gain(owl, state) - self.rate.gain(hat, state),
            GROWTH_SHARE * 10 * GROWS["Ivory Owl"],
        )

    def test_wizards_need_royals(self):
        def wizard(*others):
            return self.board(7, *others) - self.board(*others)

        gains = [wizard(*[1] * n, *[3] * (4 - n)) for n in range(5)]
        self.assertEqual(gains, sorted(gains))
        self.assertGreater(gains[4], gains[0] + 5)
        self.assertAlmostEqual(wizard(*[1] * 5), gains[4])  # only four stand in front

    def test_attack_belongs_on_a_wizard(self):
        state = table([7, 8, 1, 1, 1, 1], shop=[31])
        palm, wizard, archer = state.shop[0], state.board[0], state.board[1]
        self.assertGreater(
            self.rate.spell_gain(palm, state, wizard),
            self.rate.spell_gain(palm, state, archer) + 5,
        )
        sword = card("aa" * 16, template=22)
        hat = card("bb" * 16, template=23)
        self.assertGreater(self.rate.gain(sword, state), self.rate.gain(hat, state) + 5)
        alone = table([8, 1])
        self.assertAlmostEqual(
            self.rate.gain(sword, alone),
            self.rate.gain(hat, alone),
        )

    def test_a_royal_counts_more_than_its_stats(self):
        def points(rate, template):
            return rate.character(rate.unit(table([template]).board[0]))

        self.assertAlmostEqual(points(self.plain, 1), points(self.plain, 3))
        self.assertAlmostEqual(points(self.rate, 1), points(self.rate, 3))
        self.rate.going = True  # for the build
        self.assertGreater(points(self.rate, 1), 1.3 * points(self.rate, 3))


class PolicyTest(unittest.TestCase):
    def policy(self, going=False):
        policy = RoyalsPolicy(CATALOG, random.Random(1))
        policy.rate.going = going
        return policy

    def choose(self, state):
        return self.policy().choose(state, legal_moves(state, CATALOG))

    def bought(self, *args, **options):
        move = self.choose(table(*args, **options))
        return move.kind, move.card and move.card.template

    def test_needs_a_reason_to_go_for_the_build(self):
        def going(*args, treasure=None, number=8):
            state = table(*args, money=0, number=number)
            policy = self.policy()
            if treasure:
                owned = card("cc" * 16, Zone.TREASURE, 0, template=treasure)
                state.cards[owned.id] = owned
            policy.choose(state, legal_moves(state, CATALOG))
            return policy.rate.going

        for reason in ([5],), ([1], [5]), ([2, 2],), ([2], [2]):
            self.assertTrue(going(*reason), reason)
        self.assertTrue(going([1], treasure=20))
        for no_reason in ([1] * 7,), ([2, 4, 4],), ([7, 1], [1, 1]), ([1], [], [5]):
            self.assertFalse(going(*no_reason), no_reason)
        self.assertFalse(going([1], treasure=21))
        self.assertTrue(going([3], number=9))  # too late to wait any longer

    def test_prefers_royals_and_the_engine(self):
        self.assertEqual(self.bought((), (), [3, 1], number=2), ("buy", 1))
        full = [1, 1, 3, 3, 3, 3, 3]
        self.assertEqual(self.bought(full, (), [3, 5]), ("buy", 5))
        self.assertEqual(self.bought(full, (), [8, 7]), ("buy", 7))

    def test_what_it_pays_on_top_of_the_shop_policy(self):
        state = table(number=14)  # nothing left of the bonus for small Royals

        going = False

        def extra(template, **changes):
            offer = card("aa" * 16, template=template, **changes)
            usual = ShopPolicy(CATALOG).appeal(offer, state)
            return round(self.policy(going).appeal(offer, state) - usual, 6)

        self.assertEqual([extra(t) for t in (5, 7, 1, 3)], [2.5, 0, 0.5, 0])
        self.assertEqual(extra(1, makes_triple=True), 0.5)
        going = True
        self.assertEqual([extra(t) for t in (5, 7, 1, 3)], [5, 4, 0, 0])
        self.assertEqual(extra(1, makes_pair=True), 1)
        self.assertEqual(extra(1, makes_triple=True), 2)
        self.assertEqual(extra(3, makes_triple=True), 0)

    def test_rolls_and_strength_count_extra(self):
        state = table([3] * 7, shop=[9], number=5)

        going = False

        def values():
            found = self.policy(going).values(state, legal_moves(state, CATALOG))
            return {move.kind: value for value, move in found}

        with mock.patch.multiple("brawlin.royals", ROLL=9, STRENGTH=9):
            careful = values()
        self.assertIn("roll", careful)
        self.assertEqual(careful, values())  # they do not count yet
        going = True
        usual = values()
        with mock.patch.multiple("brawlin.royals", ROLL=0, STRENGTH=0):
            plain = values()
        self.assertAlmostEqual(usual["roll"], plain["roll"] + 0.5)
        self.assertGreater(usual["buy"], plain["buy"] + 0.5)

    def test_looks_ahead_to_the_peak(self):
        for number, ahead in ((4, 5), (10, 2), (16, 1)):
            policy, state = self.policy(), table([1], number=number, money=0)
            policy.choose(state, legal_moves(state, CATALOG))
            self.assertEqual(policy.rate.ahead, ahead)

    def test_small_royals_matter_less_late(self):
        def lead(number):
            state, policy = table(number=number), self.policy(going=True)
            royal, pig = card("aa" * 16, template=1), card("bb" * 16, template=3)
            return policy.appeal(royal, state) - policy.appeal(pig, state)

        self.assertGreater(lead(2), lead(8) + 1)
        self.assertAlmostEqual(lead(14), lead(16))

    def test_sells_neither_arthur_nor_upgraded_royals(self):
        state = table([5, 2, 9, 7, 1, 3, 9])
        worth = self.policy()._worth(state)
        order = sorted(state.board.values(), key=worth)
        self.assertEqual([c.template for c in order[-2:]], [2, 5])
        self.assertEqual(order[0].template, 3)

    def test_early_losses_are_fine_but_not_the_last_ones(self):
        from dataclasses import replace

        def options(health, going=True):
            weak = (3, {"attack": 1, "health": 1})  # far below the usual strength
            state = table([weak] * 7, (), [(9, {"cost": 3})], number=5)
            state.players[state.me] = replace(state.player, health=health)
            found = self.policy(going).values(state, legal_moves(state, CATALOG))
            return {move.kind for _, move in found}

        self.assertEqual(options(30), {"buy", "roll"})
        self.assertEqual(options(15), {"buy"})
        self.assertEqual(options(30, going=False), {"buy"})

    def test_royals_are_not_transformed(self):
        def target(*board):
            ids = [c.id for c in table(board).cards.values()]
            state = table(board, (), [(30, {"valid_targets": ids, "cost": 0})])
            found = self.policy().values(state, legal_moves(state, CATALOG))
            return [m.target.template for _, m in found if m.kind == "cast"]

        weak = {"attack": 1, "health": 1}
        self.assertEqual(target((1, weak), 9), [])
        self.assertEqual(target(1, 9), [])
        self.assertEqual(target(1, 1), [])  # nobody else to cast it on
        self.assertEqual(target((1, weak), 3), [3])

    def pick(self, *new, old=()):
        state = table([1, 1])
        cards = [card(f"{t:02x}" * 16, template=t) for t in new]
        olds = [card(f"a{n}{t:02x}".ljust(32, "0"), template=t)
                for n, t in enumerate(old)]  # fmt: skip
        state.apply(discover(*cards, replace=olds))
        move = self.choose(state)
        return move.card and move.card.template, move.target and move.target.template

    def test_sky_castle_first_and_for_good(self):
        self.assertEqual(self.pick(21, 20), (20, None))
        self.assertEqual(self.pick(23, 21), (21, None))
        self.assertEqual(self.pick(21, old=(20, 23, 23)), (21, 23))

    def test_a_refused_swap_is_not_repeated(self):
        state, policy = table([7, 2, 2, 2, 2, 1, 1], money=0), self.policy()
        moves = [policy.choose(state, legal_moves(state, CATALOG)) for _ in range(8)]
        self.assertEqual((moves[0].kind, moves[-1].kind), ("reposition", "end turn"))
        swaps = [(m.card.id, m.slot) for m in moves if m.kind == "reposition"]
        self.assertEqual(len(swaps), len(set(swaps)))

    def test_a_useful_treasure_is_not_swapped_for_a_useless_one(self):
        self.assertEqual(self.pick(23, old=(21, 21, 21)), (None, None))
        self.assertEqual(self.pick(21, old=(21, 23, 21)), (21, 23))

    def test_the_back_row_is_for_ranged_and_support(self):
        state = table([7, 2, 2, 2, 2, 1, 1], money=0)
        places = arrange(state.board.values(), CATALOG)
        self.assertEqual(places[state.board[0].id], 4)
        for cards in ([2, 2, 2, 2, 7, 1, 1], [7, 7, 2, 2, 7, 7, 7]):
            with self.subTest(cards):
                self.assertEqual(self.choose(table(cards, money=0)).kind, "end turn")


class RoyalsBotTest(unittest.TestCase):
    def test_plays_whole_games_without_an_illegal_move(self):
        timing = {"settle": 0.03, "answer_timeout": 0.5, "phase_timeout": 2.0}
        for seed in range(2):
            game = FakeGame(rounds=4, seed=seed)
            with self.subTest(seed), FakeServer("t", game=game) as server:
                with GameClient("127.0.0.1", server.port, "t") as client:
                    rng = random.Random(seed)
                    RoyalsBot(client, fake_game.CATALOG, rng, **timing).play()
                self.assertEqual(game.illegal, [])
                self.assertTrue(game.finished)

    def test_can_be_chosen(self):
        names = {"shop", "royals", "trained", "ahead", "player", "random"}
        self.assertEqual(set(BOTS), names)
        self.assertEqual(BOTS["royals"].files, ("royals.py",))


if __name__ == "__main__":
    unittest.main()
