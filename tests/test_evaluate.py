import unittest
from dataclasses import replace

from brawlin import catalog
from brawlin.catalog import CardParams
from brawlin.evaluate import (
    TREASURE_LEVEL,
    Aura,
    Evaluator,
    aura,
    summons,
    support,
    tribes_needed,
)
from brawlin.protocol import Zone
from brawlin.session import load
from brawlin.state import GameState
from tests.test_capture import CATALOG as CARDS
from tests.test_capture import RECORDINGS
from tests.test_state import card, shop_phase


def params(uuid, name, level, attack, health, text="", kind="Character", tribes=(),
           keywords=(), golden=False):  # fmt: skip
    return CardParams(
        uuid, name, name, "", "", "", level, kind, list(tribes), attack, health, text,
        list(keywords), False, True, True, level, 0, True, [], [], golden,
    )  # fmt: skip


ALL = [
    params(1, "Pig", 2, 3, 3, tribes=["Animal"]),
    params(2, "Dwarf", 2, 3, 3, tribes=["Dwarf"]),
    params(3, "Bossy", 2, 2, 2, "Your other Dwarves have +1/+1.", tribes=["Dwarf"]),
    params(4, "Mim", 2, 1, 3, "<b>Support:</b> +3 Attack", keywords=["Support"]),
    params(5, "Fighter", 6, 2, 2, "Slay: Something wonderful.", keywords=["Slay"]),
    params(6, "Banker", 6, 2, 2, "Slay: +1 Gold", keywords=["Slay"]),
    params(7, "Lordy", 6, 2, 2, "At the start of each brawl, give your Dwarves +2/+2."),
    params(8, "Plain", 6, 2, 2),
    params(9, "Archer", 2, 3, 3, "Ranged", keywords=["Ranged"]),
    params(14, "Bear", 6, 2, 2, "Last Breath: Summon a 4/4 Bear."),
    params(15, "Storm", 6, 2, 2, "+2/+2 for each spell you have cast this game."),
    params(20, "Orb", 3, 0, 0, "Your characters have +1/+1.", "Treasure"),
    params(21, "Mine", 3, 0, 0, "Your Dwarves have +2/+2.", "Treasure"),
    params(22, "Odd", 5, 0, 0, "Something strange.", "Treasure"),
    params(30, "Grace", 3, 0, 0, "Give a character +3/+3 this brawl.", "Spell"),
    params(31, "Stone", 3, 0, 0, "Give a character +3/+3 permanently.", "Spell"),
    params(32, "Brew", 3, 0, 0, "Give a Dwarf +3/+3 permanently.", "Spell"),
    params(33, "Coin", 3, 0, 0, "+1 Gold.", "Spell"),
    params(34, "Bless", 3, 0, 0, "Give your characters +1/+1 permanently.", "Spell"),
]
CATALOG = {p.uuid: p for p in ALL}


def shown(uuid, slot=0, zone=Zone.CHARACTER, **changes):
    known = CATALOG[uuid]
    stats = {"attack": known.attack, "health": known.health} | changes
    guid = f"{uuid:02x}{slot:02x}{int(zone):02x}".ljust(32, "0")
    return replace(card(guid, zone, slot, template=uuid), **stats)


def table(*uuids):
    state = GameState()
    state.apply(shop_phase())
    for slot, uuid in enumerate(uuids):
        c = shown(uuid, slot)
        state.cards[c.id] = c
    return state


class TextTest(unittest.TestCase):
    def test_constant_bonuses(self):
        for text, expected in {
            "Your characters have +1/+1.": Aura(False, None, 1, 1),
            "Your other Dwarves have +1/+1.": Aura(True, "Dwarf", 1, 1),
            "Your other Good characters have +1 Health.": Aura(True, "Good", 0, 1),
            "Your Animals have +1/+1 and are Good.": Aura(False, "Animal", 1, 1),
            "Characters in your shop have +1/+1.": None,
            "Your characters have +2 Attack until you lose a brawl.": None,
            "Your first character has +10 Attack.": None,
            "Your Upgraded characters have +3/+3.": None,
            "Become the Wolf. (Your characters have +5/+5.)": None,
        }.items():
            with self.subTest(text):
                self.assertEqual(aura(text), expected)

    def test_supports(self):
        self.assertEqual(support("<b>Support:</b> +4 Health"), Aura(True, None, 0, 4))
        text = "Ranged\n<b>Evil Support:</b> +3/+2"
        self.assertEqual(support(text), Aura(True, "Evil", 3, 2))
        self.assertIsNone(support("I get double bonuses from Supports."))

    def test_summons(self):
        self.assertAlmostEqual(summons("Summon three 2/2 Sheep."), 12)
        self.assertAlmostEqual(summons("Summon a 4/4 Bear (that summons a 6/6 Bear)."), 20)
        self.assertEqual(summons("Summon a random character."), 0)
        self.assertEqual(summons("Give a character +3/+3."), 0)

    def test_tribes(self):
        self.assertEqual(tribes_needed("give your Dwarves +2/+2"), {"Dwarf"})
        self.assertEqual(tribes_needed("give your characters +2/+2"), set())


class EvaluatorTest(unittest.TestCase):
    def setUp(self):
        self.rate = Evaluator(CATALOG)

    def gain(self, uuid, *board, **changes):
        zone = Zone.SHOP if uuid < 20 else Zone.NONE
        return self.rate.gain(shown(uuid, zone=zone, **changes), table(*board))

    def spell(self, uuid, *board):
        return self.rate.spell_gain(shown(uuid, zone=Zone.SHOP), table(*board))

    def test_stats(self):
        self.assertEqual(self.rate.board([]), 0)
        self.assertEqual(self.gain(1), 6)
        self.assertGreater(self.gain(1, attack=4, health=4), self.gain(1))
        self.assertGreater(self.gain(1), self.gain(1, attack=5, health=1))
        self.assertGreater(self.gain(9), self.gain(1))  # ranged
        hurt = replace(shown(1), damage=9)
        self.assertEqual(self.rate.board([hurt]), 0)

    def test_abilities_make_up_for_low_stats(self):
        plain, fighter, banker = self.gain(8), self.gain(5), self.gain(6)
        self.assertGreater(fighter, banker)
        self.assertGreater(banker, plain)
        self.assertGreater(self.gain(7, 2), self.gain(7, 1))  # needs a Dwarf

    def test_abilities_counted_from_the_text(self):
        plain = self.gain(8)
        self.assertAlmostEqual(self.gain(14), plain + 1.4 * 8)
        self.assertAlmostEqual(self.gain(15), plain)  # its stats already show it

    def test_bonuses_to_the_rest_of_the_board(self):
        alone = self.gain(3)
        self.assertAlmostEqual(self.gain(3, 1, 1) - alone, 0)
        # Two Dwarves each get +1/+1, and Bossy now has someone to help.
        self.assertGreaterEqual(self.gain(3, 2, 2) - alone, 4)

    def test_support_helps_the_two_who_gain_most(self):
        two, three = self.gain(4, 1, 1), self.gain(4, 1, 1, 1)
        self.assertGreater(two, self.gain(4, 1))
        self.assertAlmostEqual(two, three)

        # Mim's own 2 * sqrt(3), and attack 3 to 6 for the Pigs, not the 2/2s.
        gained = 2 * 3**0.5 + 2 * (2 * (6 * 3) ** 0.5 - 6)
        self.assertAlmostEqual(self.gain(4, 8, 1, 8, 1, 8), gained)

    def test_upgraded_cards_have_a_higher_par(self):
        upgraded = params(5, "Fighter", 6, 4, 4, "Slay: Wonderful.", golden=True)
        rate = Evaluator(CATALOG | {5: upgraded})
        self.assertAlmostEqual(
            rate.board([shown(5, attack=4, health=4)]), 2 * self.rate.board([shown(5)])
        )

    def test_a_full_board_replaces_the_weakest(self):
        full = (1, 1, 1, 1, 1, 1, 8)
        self.assertAlmostEqual(self.gain(1, *full), 2)  # 6 for the 4 of Plain
        self.assertLess(self.gain(1, *[1] * 7, attack=1, health=1), 0)

    def test_replacing_a_card_loses_its_bonuses(self):
        # The stats shown include +3 Attack from Mim in slot 5, behind 1 and 2.
        state = table(1, 1, 1, 1, 1, 4, 1)
        raised = {c.id: replace(c, attack=6) for c in state.cards.values() if c.slot in (1, 2)}
        state.cards |= raised
        mim = 2 * (1 * 3) ** 0.5
        helped = 2 * (2 * (6 * 3) ** 0.5 - 6)
        self.assertLess(mim, 6)  # the lowest stats, but worth keeping
        self.assertGreater(mim + helped, 6)
        self.assertAlmostEqual(self.rate.gain(shown(1, zone=Zone.SHOP), state), 0)

        # Bossy is a 2/2, but without it six Dwarves shown as 4/4 become 3/3.
        state = table(2, 2, 2, 2, 2, 2, 3)
        state.cards |= {
            c.id: replace(c, attack=4, health=4) for c in state.board.values() if c.slot < 6
        }
        new = shown(1, zone=Zone.SHOP, attack=4, health=4)
        self.assertLessEqual(self.rate.gain(new, state), 0)

    def test_trading_treasures(self):
        catalog = {
            1: params(1, "Pig", 2, 5, 5, tribes=["Animal"]),
            20: params(20, "Orb", 3, 0, 0, "Your characters have +1/+1.", "Treasure"),
            21: params(21, "Mine", 3, 0, 0, "Your Dwarves have +2/+2.", "Treasure"),
            22: params(22, "Odd", 3, 0, 0, "Something strange.", "Treasure"),
            23: params(23, "Odder", 5, 0, 0, "Something strange.", "Treasure"),
        }
        rate, state = Evaluator(catalog), GameState()
        for slot in range(4):
            mine = card(f"{slot:032x}", Zone.CHARACTER, slot, template=1,
                        attack=5, health=5)  # fmt: skip
            state.cards[mine.id] = mine

        def trade(new, old):
            cards = [card(f"{t:032x}", template=t) for t in (new, old)]
            return rate.trade(*cards, state)

        self.assertAlmostEqual(trade(20, 20), 0)
        self.assertAlmostEqual(trade(22, 20), -8)  # four characters lose +1/+1
        self.assertAlmostEqual(trade(20, 22), 8)
        self.assertAlmostEqual(trade(23, 22), 2 * TREASURE_LEVEL * 40)
        self.assertAlmostEqual(trade(21, 22), -3 * TREASURE_LEVEL * 40)  # no Dwarves
        mine = card("ff" * 16, template=21)
        self.assertAlmostEqual(rate.gain(mine, state), 0)

    def test_treasures(self):
        self.assertGreater(self.gain(21, 2, 2), self.gain(20, 2, 2))
        self.assertGreater(self.gain(20, 1, 1), self.gain(21, 1, 1))
        self.assertGreater(self.gain(22, 1), 0)  # unknown, so only its level counts

    def test_spells(self):
        self.assertAlmostEqual(self.spell(31, 1, 2), 6)
        self.assertLess(self.spell(30, 1, 2), self.spell(31, 1, 2))
        self.assertEqual(self.spell(32, 1), 0)  # no Dwarf to cast it on
        self.assertAlmostEqual(self.spell(34, 1, 1, 2), 6)
        self.assertIsNone(self.spell(33, 1))
        self.assertEqual(self.spell(31), 0)
        with self.assertRaises(ValueError):
            self.gain(31)

    def test_transforming(self):
        known = {p.uuid: p for p in (
            params(1, "Prince", 2, 5, 5, tribes=["Good"]),
            params(2, "Imp", 2, 1, 1, tribes=["Evil"]),
            params(3, "Cat", 2, 3, 3, tribes=["Evil"]),
            params(4, "Saint", 2, 9, 9, tribes=["Good"]),
            params(5, "Ogre", 3, 4, 4, tribes=["Evil"]),
            params(6, "Imp", 2, 2, 2, tribes=["Evil"], golden=True),
            params(7, "Prince", 2, 9, 9, tribes=["Good"], golden=True),
            params(8, "Shard", 2, 0, 0, "Transform a Good character into a new random "
                   "Evil character of the same level. Give it +1/+1 permanently.",
                   "Spell"),
            params(9, "Kiss", 3, 0, 0, "Choose a character. Transform it into a "
                   "random character that is one level higher.", "Spell"),
        )}  # fmt: skip
        rate = Evaluator(known)

        def gain(spell, target, **changes):
            old = card("ab" * 16, Zone.CHARACTER, template=target, **changes)
            state = GameState()
            state.cards[old.id] = old
            return rate.transform_gain(card("cd" * 16, template=spell), state, old)

        # An Imp or a Cat, each +1/+1: 2/2 or 4/4, so 6 on average.
        self.assertAlmostEqual(gain(8, 1, attack=5, health=5), 6 - 10)
        # It keeps the +2/+2 this one had gained.
        self.assertAlmostEqual(gain(8, 1, attack=7, health=7), 10 - 14)
        self.assertAlmostEqual(gain(8, 7, attack=9, health=9), 6 - 18)  # golden Imp
        self.assertAlmostEqual(gain(9, 2, attack=1, health=1), 8 - 2)
        self.assertIsNone(gain(9, 5, attack=4, health=4))

    def test_a_transformed_character_loses_what_its_own_text_gave(self):
        known = {p.uuid: p for p in (
            params(1, "Knight", 4, 14, 14, "+14/+14 if you have 20 or less health.",
                   tribes=["Good"], golden=True),
            params(2, "Vulture", 4, 6, 6, tribes=["Evil"], golden=True),
            params(3, "Crafty", 4, 4, 4, "+4/+4 for each Treasure you have.",
                   tribes=["Good"], golden=True),
            params(4, "Faeries", 4, 2, 2, "I have the Attack of your strongest Evil "
                   "character and the Health of your healthiest Good character.",
                   tribes=["Good"], golden=True),
            params(5, "Shard", 2, 0, 0, "Transform a Good character into a new random "
                   "Evil character of the same level. Give it +1/+1 permanently.",
                   "Spell"),
        )}  # fmt: skip
        rate = Evaluator(known)

        def gain(target, attack, health, ours=40, treasures=0):
            state = GameState()
            state.apply(shop_phase(9))
            state.players[state.me] = replace(state.player, health=ours)
            old = card("ab" * 16, Zone.CHARACTER, template=target, golden=True,
                       attack=attack, health=health)  # fmt: skip
            state.cards[old.id] = old
            for n in range(treasures):
                hat = card(f"{n}" * 32, Zone.TREASURE, n, template=99)
                state.cards[hat.id] = hat
            return rate.transform_gain(card("cd" * 16, template=5), state, old)

        # In a live game a 45/33 knight became a 24/12 vulture. (Uneven
        # attack and health count a little differently, so this is not exact.)
        self.assertAlmostEqual(gain(1, 45, 33, ours=11), (24 + 12) - (45 + 33), delta=2)
        # With more health it has no such bonus, and keeps all it gained.
        self.assertAlmostEqual(gain(1, 45, 33, ours=30), (38 + 26) - (45 + 33), delta=2)
        self.assertAlmostEqual(gain(3, 13, 13, treasures=2), (8 + 8) - 26, delta=2)
        self.assertAlmostEqual(gain(4, 30, 30), (7 + 7) - 60, delta=2)

    def test_tribes_changed_by_the_server(self):
        pig = replace(shown(1), subtypes=[5])
        self.assertEqual(self.rate.unit(pig).tribes, {"Dwarf"})


def fights(messages):
    """Each fight's round, our board, theirs, and whether we won. No draws."""
    state, boards, me = GameState(), None, ""
    for message in messages:
        if message.name == "EnterBrawlPhase":
            boards, me = {}, state.me
        elif boards is not None and message.name == "CreateCard":
            c = message["card"]
            if c.zone == Zone.CHARACTER:
                boards.setdefault(c.player, {}).setdefault(c.slot, c)
        elif boards is not None and message.name == "BrawlComplete":
            mine, theirs = boards.pop(me, {}), next(iter(boards.values()), {})
            if mine and theirs and not message["draw"]:
                won = message["winner"] == me
                yield state.round, mine.values(), theirs.values(), won
            boards = None
        state.apply(message)


@unittest.skipUnless(RECORDINGS and CARDS.exists(), "no recordings available")
class RecordedFightsTest(unittest.TestCase):
    """The stronger board should usually win, more often than by stats alone."""

    def test_predicts_the_winner(self):
        rate = Evaluator(catalog.load(CARDS))

        def stats(cards):
            return sum(c.attack + c.health for c in cards)

        total = ours = simple = 0
        for path in RECORDINGS:
            for number, mine, theirs, won in fights(e.message for e in load(path).events):
                if number < 2:
                    continue  # nearly everyone has a single starting card
                total += 1
                ours += (rate.board(mine) > rate.board(theirs)) == won
                simple += (stats(mine) > stats(theirs)) == won
        if total < 500:
            self.skipTest("too few fights to judge")
        self.assertGreater(ours / total, 0.77)
        self.assertGreater(ours / total, simple / total + 0.08)


if __name__ == "__main__":
    unittest.main()
