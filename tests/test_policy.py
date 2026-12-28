import random
import time
import unittest
from collections import Counter
from dataclasses import replace
from itertools import islice
from unittest.mock import patch

from brawlin import catalog
from brawlin.bot import ShopBot
from brawlin.client import GameClient
from brawlin.moves import legal_moves
from brawlin.policy import GROWS, GROWS_FOR, HABITS, WEIGHTS, ShopPolicy
from brawlin.protocol import Zone
from brawlin.session import load
from brawlin.state import GameState, Phase
from tests import fake_game
from tests.fake_game import FakeGame
from tests.fake_server import FakeServer
from tests.test_capture import CATALOG as CARDS
from tests.test_capture import RECORDINGS
from tests.test_evaluate import params
from tests.test_state import card, discover, gold, shop_phase

CATALOG = {
    p.uuid: p
    for p in (
        params(1, "Pig", 2, 3, 3, tribes=["Animal"]),
        params(2, "Dwarf", 2, 3, 3, tribes=["Dwarf"]),
        params(3, "Giant", 6, 20, 20, tribes=["Giant"]),
        params(4, "Mim", 2, 0, 3, "Support: +3 Attack", keywords=["Support"]),
        params(5, "Ella", 2, 3, 3, "Quest: Cast 4 spells."),
        params(6, "Familiar", 2, 3, 3, "When you cast a spell, I gain +1/+1."),
        params(7, "Sherwood Sureshot", 2, 2, 1),  # S on the tier list
        params(8, "Kitty Cutpurse", 2, 1, 1, "Slay: +1 Gold"),  # D
        params(9, "Tiny", 2, 6, 1),  # D
        params(10, "Golden Chicken", 2, 2, 2, "I sell for 2 Gold."),
        params(11, "Buyer", 2, 3, 3, "Quest: Buy 7 Dwarves."),
        params(12, "Saint", 2, 3, 3, tribes=["Good"]),
        params(20, "Hat", 2, 0, 0, "Odd.", "Treasure"),
        params(21, "Crown", 6, 0, 0, "Odd.", "Treasure"),
        params(22, "Belt", 5, 0, 0, "Odd.", "Treasure"),
        params(30, "Coin", 2, 0, 0, "+1 Gold. You can cast another spell.", "Spell"),
        params(31, "Delight", 3, 0, 0, "+1 XP.", "Spell"),
        params(32, "Stone", 3, 0, 0, "Give a character +3/+3 permanently.", "Spell"),
        params(33, "Kraken", 3, 0, 0, "Devour a character.", "Spell"),
        params(34, "Mist", 3, 0, 0, "Reduce the Attack of an enemy.", "Spell"),
        params(35, "Roll the Dice", 2, 0, 0, "Odd.", "Spell"),  # one we often cast
        params(36, "Shard", 2, 0, 0, "Transform a Good character into a new random "
               "Evil character of the same level. Give it +1/+1 permanently.", "Spell"),
        params(37, "Kiss", 3, 0, 0, "Choose a character. Transform it into a random "
               "character that is one level higher.", "Spell"),
        params(38, "Mix", 3, 0, 0, "Transform a character into a random character "
               "that is one level higher for this brawl.", "Spell"),
        params(13, "Imp", 2, 3, 3, tribes=["Evil"]),
        params(14, "Ogre", 3, 5, 5, tribes=["Evil"]),
        params(15, "Humpty Dumpty", 2, 7, 7),  # one we avoid
        params(16, "Darkwood Creeper", 5, 0, 3),  # level 5: not a transform result
        params(17, "Archer", 2, 5, 1, keywords=["Ranged"]),
        params(18, "Happy Little Tree", 2, 1, 1),
        params(19, "Bush", 2, 1, 1),
        params(41, "Shrink", 2, 0, 0, "Reduce the cost of all characters in the shop "
               "by 1.", "Spell"),
        params(42, "Dice", 2, 0, 0, "Get a random character from the shop and give it "
               "+1/+1 permanently.", "Spell"),
        params(39, "Forbidden Fruit", 2, 0, 0, "+1 Gold. Take 2 damage.", "Spell"),
        params(40, "Hero", 1, 0, 0, "", "Hero"),
    )
}
BOARD, HAND, SHOP = Zone.CHARACTER, Zone.HAND, Zone.SHOP


def table(*cards, money=5, number=5):
    """A shop turn with these (template, zone, slot, changes) cards."""
    state = GameState()
    state.apply(shop_phase(number))
    state.apply(gold(money - state.gold))
    for template, zone, slot, changes in cards:
        known = CATALOG[template]
        stats = {"attack": known.attack, "health": known.health}
        c = card(f"{int(zone):02x}{slot:02x}".ljust(32, "0"), zone, slot,
                 template=template, **(stats | changes))  # fmt: skip
        if zone == SHOP and c.cost > money:
            c = replace(c, movable=False)
        state.cards[c.id] = c
    return state


def shop(template, slot=0, **changes):
    return template, SHOP, slot, changes


def board(*templates, **changes):
    return [(t, BOARD, slot, changes) for slot, t in enumerate(templates)]


def hand(*templates, **changes):
    return [(t, HAND, slot, changes) for slot, t in enumerate(templates)]


class PolicyTest(unittest.TestCase):
    def choose(self, state):
        policy = ShopPolicy(CATALOG, random.Random(1))
        return policy.choose(state, legal_moves(state, CATALOG))

    def decide(self, *cards, **turn):
        """What it does, and to which kind of card."""
        move = self.choose(table(*cards, **turn))
        return move.kind, move.card and move.card.template

    def values(self, *cards, **turn):
        """Each way to spend gold: (kind, template, zone) and its value."""
        state = table(*cards, **turn)
        options = ShopPolicy(CATALOG).values(state, legal_moves(state, CATALOG))
        return {
            (m.kind, m.card and m.card.template, m.card and m.card.zone): value
            for value, m in options
        }

    def test_buys_early_and_rolls_late(self):
        cards = [*board(1, 1, 1, 1, 1, 1), shop(2)]
        self.assertEqual(self.decide(*cards, number=2), ("buy", 2))
        for c in cards[:-1]:
            c[3].update(attack=30, health=30)  # a strong board can wait
        self.assertEqual(self.decide(*cards, number=12), ("roll", None))

    def test_kitty_cutpurse_is_not_a_first_pick(self):
        cards = [shop(8), shop(9, 1), shop(7, 2)]
        self.assertEqual(self.decide(*cards, money=2, number=1), ("buy", 7))
        self.assertEqual(self.decide(*cards[:2], money=2, number=1), ("buy", 9))

    def test_fills_the_board_before_rolling_or_paying_for_spells(self):
        spells = [shop(31, 4, cost=4), shop(30, 5, cost=0)]
        for number in (5, 12):
            kinds = {kind for kind, *_ in self.values(
                *board(3, 3, 3, 3, 3), shop(1), *spells, number=number)}  # fmt: skip
            self.assertEqual(kinds, {"buy", "cast"})
            values = self.values(*board(*[3] * 5), shop(1), *spells, number=number)
            self.assertNotIn(("cast", 31, SHOP), values)
        # With one gap, or nobody to buy, it may do either.
        self.assertIn(("roll", None, None), self.values(*board(*[3] * 6), shop(1)))
        self.assertIn(("roll", None, None), self.values(*board(1), shop(3, cost=9)))

    def appeal(self, template, *cards, number=2, level=2, **changes):
        state = table(*cards, number=number)
        state.players[state.me] = replace(state.player, level=level)
        new = card("ff" * 16, template=template, **changes)
        return ShopPolicy(CATALOG).appeal(new, state)

    def test_higher_levels_matter_more_early(self):
        def lead(level):
            state = table(shop(1), shop(3, 1, cost=2, attack=3, health=3))
            state.players[state.me] = replace(state.player, level=level)
            values = ShopPolicy(CATALOG).values(state, legal_moves(state, CATALOG))
            pig, giant = (v for v, m in values if m.kind == "buy")
            return giant - pig

        self.assertGreater(lead(3), lead(4) + 0.5)

    def test_tier_lists_count_until_level_4(self):
        lead = self.appeal(7) - self.appeal(8)
        self.assertGreater(lead, self.appeal(7, level=4) - self.appeal(8, level=4))
        self.assertAlmostEqual(self.appeal(1), 0)

    def test_what_makes_a_card_appealing(self):
        self.assertGreater(self.appeal(1, makes_pair=True), self.appeal(1))
        self.assertGreater(
            self.appeal(1, makes_triple=True), self.appeal(1, makes_pair=True)
        )
        self.assertGreater(self.appeal(1, *board(1, 1)), self.appeal(1, *board(1)))
        self.assertAlmostEqual(self.appeal(1, *board(2, 2)), self.appeal(1))
        self.assertAlmostEqual(self.appeal(12, *board(12)), self.appeal(12))
        self.assertGreater(self.appeal(5), self.appeal(5, number=8))
        self.assertAlmostEqual(self.appeal(5, number=20), 0)
        self.assertAlmostEqual(self.appeal(11), 0)  # needs Dwarves
        self.assertGreater(self.appeal(11, *board(2)), 1)

    def test_golden_chicken_is_for_selling(self):
        self.assertGreater(self.appeal(10, level=5), self.appeal(10) + 1)
        cards = [*board(*[3] * 7), *hand(5, 11, 10, 7, attack=1, health=1)]
        new = shop(3, makes_pair=True, movable=False)
        self.assertEqual(self.decide(*cards, new), ("sell", 10))

    def test_a_triple_is_worth_buying_late(self):
        cards = [*board(1, 1, 2, 2), shop(1, makes_triple=True), shop(2, 1)]
        self.assertEqual(self.decide(*cards, number=12), ("buy", 1))

    def test_an_empty_board_comes_first(self):
        spell = shop(34, 5, cost=1)
        self.assertEqual(self.decide(shop(1), spell, number=1), ("buy", 1))
        full = [*board(*[2] * 7), shop(1), spell]
        self.assertEqual(self.decide(*full, number=3), ("cast", 34))

    def test_pays_more_for_what_grows(self):
        seen = self.values(shop(18, cost=2), shop(19, 1, cost=2), number=2)
        # The same card otherwise, but for how often our player buys the Tree.
        habit = HABITS["characters"]["Happy Little Tree"]
        grows = WEIGHTS["strength"] * GROWS["Happy Little Tree"] * GROWS_FOR / 5
        tree, bush = seen["buy", 18, SHOP], seen["buy", 19, SHOP]
        self.assertAlmostEqual(tree - bush, habit + grows)

    def test_spends_spare_gold_on_spells_with_a_board_to_fill(self):
        cards = [*board(1, 1, 1), shop(2, cost=2), shop(34, 5, cost=1)]
        self.assertIn(("cast", 34, SHOP), self.values(*cards, money=3))
        self.assertNotIn(("cast", 34, SHOP), self.values(*cards, money=2))

    def test_a_spell_that_brings_a_character_is_like_buying_one(self):
        dice = ("cast", 42, SHOP)
        cards = [shop(2, cost=2), shop(42, 5, cost=2)]
        self.assertIn(dice, self.values(*board(1, 1, 1), *cards, money=2))
        weak, better = board(*[1] * 7), shop(14, attack=16, health=16)
        self.assertIn(dice, self.values(*weak, better, cards[1], number=9))
        full = [*board(*[3] * 7), *hand(5, 6, 11, 12)]
        self.assertNotIn(dice, self.values(*full, *cards))

    def discounts(self, *cards, characters=3, money=2):
        pigs = [shop(t, slot, cost=2) for slot, t in enumerate((1, 2, 5)[:characters])]
        state = table(*cards, *pigs, shop(41, 5, cost=2), money=money, number=1)
        state.gold_per_turn = money
        options = ShopPolicy(CATALOG).values(state, legal_moves(state, CATALOG))
        return any(m.card.template == 41 for _, m in options if m.kind == "cast")

    def test_makes_characters_cheaper_when_that_gets_more_of_them(self):
        # None now and three next round, instead of one and one.
        self.assertTrue(self.discounts())
        self.assertFalse(self.discounts(characters=1))
        self.assertFalse(self.discounts(money=12))  # we can buy them all anyway
        crowded = [*board(*[3] * 7), *hand(3, 3)]
        self.assertFalse(self.discounts(*crowded))  # no room for the third

    def test_keeps_a_cheaper_shop_for_next_round(self):
        def end(size, cost):
            return self.decide(*board(*[3] * size), shop(1, cost=cost), money=0)[0]

        self.assertEqual(end(3, 1), "lock")
        self.assertEqual(end(3, 2), "end turn")
        self.assertEqual(end(7, 1), "end turn")

    def test_where_new_cards_go(self):
        move = self.choose(table(*board(1), shop(2), number=2))
        self.assertEqual((move.zone, move.slot), (BOARD, 1))
        move = self.choose(table(*board(1), shop(4, makes_pair=True), number=2))
        self.assertEqual((move.zone, move.slot), (BOARD, 5))
        full = board(1, 1, 1, 1, 1, 1, 1)
        move = self.choose(table(*full, shop(1, makes_pair=True)))
        self.assertEqual((move.zone, move.slot), (HAND, 0))

    def test_sells_the_least_useful_card_for_room(self):
        # The lone Dwarf, not a pair, nor anything on the board.
        cards = [*board(*[3] * 7), *hand(1, 1, 2, 5, attack=1, health=1)]
        new = shop(3, makes_pair=True, movable=False, attack=20, health=20)
        self.assertEqual(self.decide(*cards, new), ("sell", 2))

    def test_sells_to_afford_a_triple_but_not_its_copies(self):
        cards = [*board(*[3] * 7), *hand(1, 1, 2, attack=1, health=1)]
        wanted = shop(1, makes_triple=True, cost=3)
        self.assertEqual(self.decide(*cards, wanted, money=2), ("sell", 2))
        # Another pair would go before the copy that is needed.
        mine = [*board(3, 3, 3, 3, 3, 3, 5), *hand(5, 2, 2)]
        wanted = shop(5, makes_triple=True, cost=3)
        self.assertEqual(self.decide(*mine, wanted, money=2), ("sell", 2))
        # Selling the one spare card would not be enough here, and nothing is
        # sold just to afford an ordinary card.
        for new in (shop(1, makes_triple=True, cost=6), shop(2, cost=3)):
            kinds = {kind for kind, *_ in self.values(*cards, new, money=2)}
            self.assertEqual(kinds, {"roll"})

    def test_sells_from_the_hand_rather_than_the_board(self):
        cards = [*board(3, 3, 3, 3, 3, 3, 2), *hand(1, 5, 6, 4, attack=3, health=3)]
        new = shop(3, makes_pair=True, movable=False)
        sales = [zone for kind, _, zone in self.values(*cards, new) if kind == "sell"]
        self.assertEqual(sales, [HAND])

    def fruit(self, *cards, health=40, money=2):
        """What it does with Forbidden Fruit in the shop, and with the gold."""
        spell = shop(39, 5, cost=0)
        state = table(*board(*[3] * 7), *cards, spell, money=money)
        state.players[state.me] = replace(state.player, health=health)
        policy = ShopPolicy(CATALOG)
        found = policy.values(state, legal_moves(state, CATALOG))
        cast = any(m.kind == "cast" for _, m in found)
        best = policy.choose(state, legal_moves(state, CATALOG))
        return cast, best.card and best.card.template

    def test_pays_health_for_gold_only_to_buy_what_it_wants(self):
        wanted = shop(3, 0, cost=3, attack=40, health=40)
        self.assertEqual(self.fruit(wanted), (True, 39))
        self.assertFalse(self.fruit()[0])  # it would only roll
        self.assertFalse(self.fruit(shop(1, 0, cost=3))[0])  # nor for a bad card
        self.assertFalse(self.fruit(wanted, money=1)[0])  # still not enough
        self.assertEqual(self.fruit(wanted, money=3), (False, 3))  # not needed
        self.assertFalse(self.fruit(wanted, health=17)[0])
        self.assertTrue(self.fruit(wanted, health=18)[0])

    def arranged(self, *templates):
        return list(self.places(*templates).values())

    def places(self, *templates):
        """The board after tidying it, as templates by slot."""
        policy, state = ShopPolicy(CATALOG), table(*board(*templates), money=0)
        for _ in range(9):
            move = policy.choose(state, legal_moves(state, CATALOG))
            if move.kind != "reposition":
                return {s: c.template for s, c in sorted(state.board.items())}
            if other := state.board.get(move.slot):
                state.cards[other.id] = replace(other, slot=move.card.slot)
            state.cards[move.card.id] = replace(move.card, slot=move.slot)
        self.fail("it never stops")

    def test_hides_what_only_works_alive(self):
        # Creeper (16) goes to the back row, but Support (4) goes first.
        self.assertEqual(self.arranged(16, 1, 1, 1, 1, 3, 1), [3, 1, 1, 1, 1, 1, 16])
        self.assertEqual(self.arranged(16, 1, 1, 1, 4, 17, 4), [17, 1, 1, 1, 4, 4, 16])
        self.assertEqual(self.arranged(4, 1, 1, 1, 16, 4, 4), [1, 1, 16, 1, 4, 4, 4])
        self.assertEqual(self.arranged(16, 1, 1, 1, 4, 4, 4), [1, 16, 1, 1, 4, 4, 4])

    def test_uses_an_empty_place_in_the_back_row(self):
        self.assertEqual(self.places(1, 16, 1), {0: 1, 1: 1, 4: 16})
        # And a new one goes there at once.
        state = table(*board(1), shop(16, 0, cost=1))
        found = ShopPolicy(CATALOG).values(state, legal_moves(state, CATALOG))
        self.assertTrue(any(m.kind == "buy" and m.slot == 5 for _, m in found))

    def test_with_no_room_a_triple_goes_into_the_hand(self):
        new = shop(1, 0, cost=2, makes_triple=True)
        state = table(*board(1, 1, *[3] * 5), *hand(3, 3, 3, 3), new)
        found = ShopPolicy(CATALOG).values(state, legal_moves(state, CATALOG))
        places = [(m.zone, m.slot) for _, m in found if m.kind == "buy"]
        self.assertEqual(places, [(HAND, 0)])

    def test_waits_for_a_triple_it_cannot_afford(self):
        wanted = shop(1, makes_triple=True, cost=6)
        state = table(*board(1, 1), wanted, money=1, number=12)
        self.assertEqual(self.choose(state).kind, "lock")
        state.shop_locked = True
        self.assertEqual(self.choose(state).kind, "end turn")

    def test_locks_for_a_pair_early_but_not_late(self):
        cards = [*board(1), shop(1, makes_pair=True, cost=3)]
        self.assertEqual(self.decide(*cards, money=0, number=3)[0], "lock")
        self.assertEqual(self.decide(*cards, money=0, number=8)[0], "end turn")
        plain = [*board(1), shop(2, cost=3)]
        self.assertEqual(self.decide(*plain, money=0, number=3)[0], "end turn")

    def test_rolling_would_lose_a_pair(self):
        def roll(**changes):
            state = table(*board(1), shop(1, cost=9, **changes))
            values = ShopPolicy(CATALOG).values(state, legal_moves(state, CATALOG))
            return next(value for value, move in values if move.kind == "roll")

        self.assertLess(roll(makes_pair=True), roll())

    def test_which_spell(self):
        dull = shop(34, 5, cost=1)
        full = board(*[2] * 6)
        for better in (shop(30, 4, cost=0), shop(31, 4, cost=1), shop(35, 4, cost=1)):
            with self.subTest(better[0]):
                done = self.decide(*full, dull, better, number=3)
                self.assertEqual(done, ("cast", better[0]))

        coin = self.values(*full, dull, shop(30, 4, cost=0))
        spells = {key[1]: value for key, value in coin.items() if key[0] == "cast"}
        self.assertGreater(spells[30], spells[34] + 1)

    def test_characters_that_like_spells(self):
        def cast(*others):
            state = table(*others, shop(34, 5, cost=1))
            values = ShopPolicy(CATALOG).values(state, legal_moves(state, CATALOG))
            return next(value for value, move in values if move.kind == "cast")

        self.assertGreater(cast(*board(6)), cast(*board(1)))

    def test_spell_targets(self):
        cards = [*board(1, 3), *hand(2, attack=1, health=1)]
        ids = [c.id for c in table(*cards).cards.values()]
        on = {"valid_targets": ids, "cost": 0}
        policy = ShopPolicy(CATALOG)

        def target(state):
            values = policy.values(state, legal_moves(state, CATALOG))
            return [m.target.template for _, m in values if m.kind == "cast"]

        self.assertEqual(target(table(*cards, shop(32, **on))), [3])
        self.assertEqual(target(table(*cards, shop(33, **on))), [2])
        on["valid_targets"] = ids[:2]
        self.assertEqual(target(table(*cards, shop(33, **on))), [])

    def test_transforms_only_what_gets_better(self):
        def target(spell, *cards):
            ids = [c.id for c in table(*cards).cards.values()]
            state = table(*cards, shop(spell, 5, cost=0, valid_targets=ids))
            values = ShopPolicy(CATALOG).values(state, legal_moves(state, CATALOG))
            found = [m.target for _, m in values if m.kind == "cast"]
            return found[0].slot if found else None

        weak, prince = {"attack": 1, "health": 1}, {"attack": 9, "health": 9}
        ones = [(12, BOARD, 0, prince), (12, BOARD, 1, weak)]
        # The first live game: a 5/5 Frog Prince became a 5/1. Bonuses are kept,
        # so what counts is the card itself.
        strong = [(15, BOARD, 0, {})]
        self.assertIsNone(target(36, *strong))
        self.assertIsNone(target(36, *ones))  # a pair
        self.assertEqual(target(36, strong[0], (12, BOARD, 1, weak)), 1)
        self.assertEqual(target(37, (1, BOARD, 0, {})), 0)
        self.assertIsNone(target(37, (3, BOARD, 0, {})))  # nothing above level 6
        self.assertEqual(target(37, (1, HAND, 0, {})), 0)
        self.assertIsNone(target(38, (1, HAND, 0, {})))  # over before it is played

    def options(self, *cards, health=40, **turn):
        state = table(*cards, **turn)
        state.players[state.me] = replace(state.player, health=health)
        values = ShopPolicy(CATALOG).values(state, legal_moves(state, CATALOG))
        return {(m.kind, m.card and m.card.template) for _, m in values}

    def test_buys_upgrades_first_when_behind(self):
        better = shop(14, attack=16, health=16)
        spells = [shop(31, 4, cost=4), shop(34, 5, cost=1), shop(30, 6, cost=0)]
        weak = board(*[1] * 7)
        shown = self.options(*weak, better, shop(2, 1), *spells, number=9)
        self.assertEqual(shown, {("buy", 14), ("cast", 30)})

        strong = board(*[1] * 7, attack=8, health=8)
        everything = self.options(*strong, better, *spells, number=5)
        self.assertLessEqual({("roll", None), ("cast", 31)}, everything)
        # The same board, close to losing.
        shown = self.options(*strong, better, *spells, number=5, health=15)
        self.assertEqual(shown, {("buy", 14), ("cast", 30)})

    def test_what_counts_as_an_upgrade(self):
        weak = board(*[1] * 7)
        for new in (shop(2), shop(15), shop(14, attack=12, health=12, cost=9)):
            with self.subTest(new[0]):  # no gain, one we avoid, too expensive
                shown = self.options(*weak, new, number=9)
                self.assertIn(("roll", None), shown)
        # A lasting bonus to a character counts, and a triple is always welcome.
        ids = [c.id for c in table(*weak).cards.values()]
        stone = shop(32, 5, cost=1, valid_targets=ids)
        better = shop(14, 1, attack=12, health=12)
        weaker = board(*[1] * 7, attack=1, health=1)
        self.assertEqual(self.options(*weaker, stone, number=9), {("cast", 32)})
        triple = shop(1, 2, makes_triple=True, attack=1, health=1)
        shown = self.options(*weak, better, triple, number=9)
        self.assertEqual(shown, {("buy", 14), ("buy", 1)})

    def test_plays_from_the_hand(self):
        move = self.choose(table(*board(1, 1), *hand(2), money=0))
        self.assertEqual((move.kind, move.zone, move.slot), ("play", BOARD, 2))
        cards = [*board(3, 3, 1, 3, 3, 3, 3), *hand(3)]
        move = self.choose(table(*cards, money=0))
        self.assertEqual((move.kind, move.zone, move.slot), ("play", BOARD, 2))
        same = [*board(*[3] * 7), *hand(1)]
        self.assertEqual(self.decide(*same, money=0)[0], "end turn")

    def test_does_not_play_the_same_card_twice_in_a_round(self):
        policy = ShopPolicy(CATALOG)
        state = table(*board(1), *hand(2), money=0)
        kinds = []
        for number in (5, 5, 6):
            state.round = number
            kinds.append(policy.choose(state, legal_moves(state, CATALOG)).kind)
        self.assertEqual(kinds, ["play", "end turn", "play"])

    def test_fills_a_slot_with_a_card_it_played_before(self):
        # In a live game, a triple took cards off the board, and the bot fought
        # with two empty slots because it had already played those in its hand.
        policy = ShopPolicy(CATALOG)
        state = table(*board(3, 3, 1, 3, 3, 3, 3), *hand(3), money=0)

        def choose():
            moves = legal_moves(state, CATALOG)
            while (move := policy.choose(state, moves)).kind == "reposition":
                pass  # places are another matter: see test_positions.py
            return move

        self.assertEqual(choose().kind, "play")
        self.assertEqual(choose().kind, "end turn")
        weak = state.board[6]
        del state.cards[weak.id]
        state.cards["f" * 32] = replace(weak, id="f" * 32, attack=1, health=1)
        self.assertEqual(choose().kind, "end turn")  # never twice on a full board
        del state.cards[state.board[4].id]
        move = choose()
        self.assertEqual((move.kind, move.zone, move.slot), ("play", BOARD, 4))

    def low(self, health=15, money=5, cost=5, gain=6, number=5):
        """What it may do with a card that is a little better than what we have."""
        state = table(*board(*[3] * 7), money=money, number=number)
        offer = card("5e" * 16, SHOP, 0, template=3, cost=cost, attack=gain, health=gain)
        state.cards[offer.id] = offer
        state.players[state.me] = replace(state.player, health=health)
        found = ShopPolicy(CATALOG).values(state, legal_moves(state, CATALOG))
        return {move.kind for _, move in found}

    def test_low_on_health_it_buys_rather_than_roll_the_gold_away(self):
        gain = CATALOG[3].attack + 3
        self.assertEqual(self.low(gain=gain), {"buy"})
        self.assertIn("roll", self.low(gain=gain, money=6))  # can still afford it then
        self.assertIn("roll", self.low(gain=gain, health=40))
        # Round 15: our board is weaker than usual, but we can still lose a few.
        self.assertIn("roll", self.low(gain=gain, health=40, number=15))
        self.assertIn("roll", self.low(gain=gain - 2))  # hardly better than ours

    def pick(self, *new, old=()):
        cards = [card(f"{t:02x}" * 16, template=t) for t in new]
        olds = [card(f"a{t:02x}".ljust(32, "0"), template=t) for t in old]
        state = table(*board(1))
        state.apply(discover(*cards, replace=olds))
        move = self.choose(state)
        found = move.card and move.card.template, move.target and move.target.template
        return move.kind, *found

    def test_picks(self):
        self.assertEqual(self.pick(20, 21), ("pick", 21, None))
        self.assertEqual(self.pick(21, 20, old=(22, 20, 21)), ("pick", 21, 20))
        self.assertEqual(self.pick(20, old=(22, 21)), ("skip", None, None))
        self.assertEqual(self.pick(1, 3), ("pick", 3, None))
        self.assertEqual(self.pick(40), ("pick", 40, None))


class ShopBotTest(unittest.TestCase):
    def test_plays_whole_games_without_an_illegal_move(self):
        for seed in range(2):
            with self.subTest(seed=seed):
                game = FakeGame(rounds=8, seed=seed)
                with FakeServer("t", game=game) as server:
                    with GameClient("127.0.0.1", server.port, "t") as client:
                        bot = ShopBot(
                            client, fake_game.CATALOG, random.Random(seed),
                            settle=0.03, answer_timeout=1.0, phase_timeout=2.0,
                        )  # fmt: skip
                        self.assertEqual(bot.play(), 4)
                        self.assertEqual(client.errors, [])
                    time.sleep(0.05)
                self.assertEqual(server.problems, [])
                self.assertEqual(game.illegal, [])
                self.assertEqual(bot.unanswered, [])
                self.assertTrue(game.left)
                self.assertLessEqual({"MoveCard", "Roll", "CastSpell"}, game.kinds)


def decisions(messages):
    """The state before each purchase, spell and paid roll, and what it was."""
    state = GameState()
    for message, after in zip(messages, [*messages[1:], None], strict=True):
        paid = message.name == "ModifyGold" and message["change"] <= 0
        if paid and after and state.phase is Phase.SHOP and not state.choice:
            chosen = state.cards.get(after["card"]) if "card" in after.fields else None
            if after.name == "Roll":
                yield state, ("roll", None)
            elif after.name == "CastSpell":
                yield state, ("cast", after["card"])
            elif after.name == "MoveCard" and chosen and chosen.zone == Zone.SHOP:
                yield state, ("buy", chosen.id)
        state.apply(message)


@unittest.skipUnless(RECORDINGS and CARDS.exists(), "no recordings available")
class RecordedDecisionsTest(unittest.TestCase):
    # Buying upgrades when behind differs from our player on purpose.
    @patch.object(ShopPolicy, "_behind", return_value=False)
    def test_agrees_with_our_player(self, _):
        cards = catalog.load(CARDS)
        policy = ShopPolicy(cards)
        agreed, total = Counter(), Counter()
        for path in RECORDINGS:
            found = decisions([e.message for e in load(path).events])
            for state, done in islice(found, 0, None, 3):  # some of every game
                values = policy.values(state, legal_moves(state, cards))
                if len(values) < 2:
                    continue
                move = max(values, key=lambda option: option[0])[1]
                total[done[0]] += 1
                agreed[done[0]] += (move.kind, move.card and move.card.id) == done
        if total.total() < 1000:
            self.skipTest("too few decisions to judge")
        self.assertGreater(agreed.total() / total.total(), 0.6)
        self.assertGreater(agreed["buy"] / total["buy"], 0.4)


if __name__ == "__main__":
    unittest.main()
