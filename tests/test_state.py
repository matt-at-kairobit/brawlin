import unittest

from brawlin.protocol import Card, Message, Player, Zone
from brawlin.state import GameState, Phase


def card(guid, zone=Zone.SHOP, slot=0, player="me", template=1, **changes):
    values = dict(
        id=guid, template=template, locked=False, targeted=False, golden=False,
        movable=True, makes_pair=False, makes_triple=False, zone=zone, slot=slot,
        cost=2, attack=1, health=1, counter=0, damage=0, subtypes=None,
        keywords=None, valid_targets=None, player=player, art="", name="", frame="",
    )  # fmt: skip
    return Card(**values | changes)


def player(guid="me", gold=5, health=40, hero="hero-1"):
    return Player(health, gold, 0, 3, 2, 1, 0, 0, 11, guid, guid, hero, 50)


def message(name, **fields):
    return Message(name, fields)


def create(*args, **kwargs):
    return message("CreateCard", card=card(*args, **kwargs))


def shop_phase(round_=1, **kwargs):
    return message(
        "EnterShopPhase", player=player(**kwargs), next_opponent="bot-1",
        round=round_, gold_per_turn=3,
    )  # fmt: skip


def discover(*cards, replace=(), skip=2):
    return message(
        "PresentDiscover", text="Choose a Treasure", can_skip=True, skip_value=skip,
        choices=list(cards), replace_choices=list(replace),
    )  # fmt: skip


def gold(change, who="me"):
    return message("ModifyGold", player=who, change=change)


class GameStateTest(unittest.TestCase):
    def play(self, *messages, state=None):
        state = state or GameState()
        for item in messages:
            state.apply(item)
        return state

    def test_hero_pick(self):
        options = [card("hero-1", Zone.NONE, template=50), card("hero-2", Zone.NONE)]
        state = self.play(
            message(
                "PresentHeroDiscover", text="Choose Your Hero", can_skip=False,
                choices=[{"card": c, "owned": True, "prices": []} for c in options],
            ),
        )  # fmt: skip
        self.assertIs(state.phase, Phase.HERO)
        self.assertEqual(state.choice.cards, tuple(options))
        self.play(shop_phase(), state=state)
        self.assertIs(state.phase, Phase.SHOP)
        self.assertIsNone(state.choice)
        self.assertEqual(state.hero.template, 50)

    def test_buy_play_cast_and_sell(self):
        state = self.play(
            shop_phase(), create("b", slot=3), create("a", slot=1), create("s", slot=5)
        )
        self.assertEqual(list(state.shop), [1, 3, 5])
        self.play(
            gold(-2),
            message("MoveCard", card="b", zone=Zone.HAND, slot=0),
            message("MoveCard", card="b", zone=Zone.CHARACTER, slot=4),
            gold(0),
            message("CastSpell", card="s", target="b"),
            message("MoveCard", card="s", zone=Zone.SPELL, slot=0),
            message("UpdateCard", card=card("s", Zone.SPELL)),
            state=state,
        )
        self.assertEqual((state.gold, list(state.shop), state.hand), (3, [1], {}))
        self.assertNotIn("s", state.cards)
        self.assertEqual(state.board[4].id, "b")
        self.play(message("RemoveCard", card="b"), gold(1), state=state)
        self.assertEqual((state.gold, state.board), (4, {}))

    def test_combat_copies_never_touch_our_cards(self):
        state = self.play(
            message("AddPlayer", player=player("bot-1", hero="hero-9")),
            shop_phase(),
            create("a", Zone.CHARACTER),
            message("EnterBrawlPhase", first=None, second=None),
            create("copy", Zone.CHARACTER),
            create("theirs", Zone.CHARACTER, player="bot-1"),
            message("Death", card="copy"),
        )
        self.assertEqual(list(state.cards), ["a"])
        self.assertEqual(list(state.combat), ["theirs"])
        self.assertEqual(state.find("theirs").player, "bot-1")
        self.play(
            message("BrawlComplete", draw=False, damage=3, winner="bot-1", loser="me"),
            state=state,
        )
        self.assertEqual(state.health, 37)
        self.play(
            message("UpdateCard", card=card("hero-1", Zone.HERO, health=38)),
            state=state,
        )
        self.assertEqual(state.health, 38)  # the server's figure wins
        self.play(shop_phase(2), create("a", Zone.CHARACTER, 2), state=state)
        self.assertEqual((state.combat, list(state.board)), ({}, [2]))

    def test_choice_taken(self):
        t = card("t", Zone.TREASURE)
        state = self.play(shop_phase(), discover(t))
        self.assertEqual(state.choice.skip_value, 2)
        self.play(create("t", Zone.TREASURE), state=state)
        self.assertIsNone(state.choice)
        self.assertEqual(state.treasures[0].id, "t")

    def test_choice_skipped(self):
        state = self.play(shop_phase(), discover(card("t")), gold(2, "bot-1"))
        self.assertIsNotNone(state.choice)
        self.assertIsNone(self.play(gold(2), state=state).choice)

    def test_replacing_a_treasure_that_pays_is_not_a_skip(self):
        old = card("old", Zone.TREASURE)
        state = self.play(
            shop_phase(), create("old", Zone.TREASURE),
            discover(card("t"), replace=[old]),
            message("RemoveCard", card="old"), gold(2),
        )  # fmt: skip
        self.assertIsNotNone(state.choice)
        self.play(create("t", Zone.TREASURE), state=state)
        self.assertIsNone(state.choice)

    def test_new_hero_gets_a_new_id(self):
        state = self.play(
            shop_phase(), discover(card("x", Zone.NONE, template=77), skip=0),
            create("hero-2", Zone.HERO, template=77, health=22),
        )  # fmt: skip
        self.assertIsNone(state.choice)
        self.assertEqual((state.hero.id, state.health), ("hero-2", 22))
        self.assertEqual(state.player.hero_template, 77)

    def test_rejoining_starts_over(self):
        state = self.play(shop_phase(7), create("a", Zone.CHARACTER))
        self.play(message("ConnectionInfo", session="", build=""), state=state)
        self.assertEqual((state.round, state.cards, state.me), (0, {}, ""))

    def test_results(self):
        state = self.play(shop_phase(), message("EnterResultsPhase", placement=3))
        self.assertIs(state.phase, Phase.OVER)
        self.assertEqual(state.placement, 3)
