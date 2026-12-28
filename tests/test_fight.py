import random
import unittest

from brawlin import catalog
from brawlin.fight import Cards, Fight, Fighter, Side, near, unknown
from brawlin.replay import recorded, replay_game
from brawlin.session import load
from tests.test_capture import CATALOG as CARDS
from tests.test_capture import RECORDINGS
from tests.test_evaluate import params

ALL = [
    params(1, "Soldier", 2, 3, 3),
    params(2, "Archer", 2, 3, 3, "Ranged", keywords=["Ranged"]),
    params(3, "Bird", 2, 3, 3, "Flying", keywords=["Flying"]),
    params(4, "Wall", 2, 0, 9),
    params(5, "Court Wizard", 4, 4, 2, "Ranged", keywords=["Ranged"]),
    params(6, "King", 4, 5, 5, tribes=["Royal"]),
    params(7, "Mim", 2, 0, 3, "<b>Support:</b> +3 Attack", keywords=["Support"]),
    params(8, "Bossy", 2, 2, 2, "Your other Dwarves have +1/+1.", tribes=["Dwarf"]),
    params(9, "Dwarf", 2, 3, 3, tribes=["Dwarf"]),
    params(10, "Black Cat", 2, 1, 1, "Last Breath: Summon a 1/1 Cat."),
    params(11, "Cat", 1, 1, 1),
    params(12, "Cat", 1, 2, 2),
    params(13, "Black Cat", 2, 2, 2, "Last Breath: a 2/2 Cat.", golden=True),
    params(14, "Vain-Pire", 3, 4, 4, "Slay: +1/+1.", keywords=["Slay"]),
    params(15, "Baba Yaga", 5, 3, 6, "Support: +3 Attack", keywords=["Support"]),
    params(16, "Romeo", 3, 5, 3, "Last Breath: Juliet."),
    params(17, "Juliet", 4, 7, 7),
    params(18, "Medusa", 4, 3, 3, "Statue."),
    params(19, "Statue", 1, 0, 6),
    params(26, "Statue", 1, 0, 3),
    params(27, "Medusa", 4, 6, 6, "Statue.", golden=True),
    params(20, "Southern Siren", 5, 8, 4, "Slay: copy it.", keywords=["Slay"]),
    params(21, "Trojan Donkey", 3, 2, 6, "When I survive damage, summon."),
    params(22, "Soltak Ancient", 4, 0, 20, "Protects those behind."),
    params(23, "Riddle", 4, 1, 1, "Something no one wrote down."),
    params(24, "Lightning Dragon", 6, 9, 1, "Attacks at once."),
    params(25, "Ashwood Elm", 5, 0, 8, "Health as attack.", tribes=["Treant"]),
    params(35, "Echowood", 6, 1, 1, "Grows with others.", tribes=["Treant"]),
    params(36, "Echowood", 6, 2, 2, "Grows twice.", golden=True, tribes=["Treant"]),
    params(37, "Cupid", 5, 1, 10, "In love.", keywords=["Flying", "Ranged"]),
    params(38, "Burn Beard", 6, 4, 20, "Attack is health.", tribes=["Treant"]),
    params(39, "The Round Table", 6, 0, 0, "Raise the lower.", "Treasure"),
    params(29, "Bat", 2, 3, 3, tribes=["Monster"]),
    params(30, "Hermes' Sandals", 2, 0, 0, "Go first.", "Treasure"),
    params(31, "Orb", 3, 0, 0, "Your characters have +1/+1.", "Treasure"),
    params(32, "Mimic", 6, 0, 0, "Double.", "Treasure"),
    params(33, "Monkey's Paw", 4, 0, 0, "Fewer than seven.", "Treasure"),
    params(28, "Triply", 5, 9, 9, golden=True),
    params(34, "Mirror Mirror", 7, 0, 0, "Copy those in front.", "Treasure"),
    params(40, "Earthquake", 3, 0, 0, "2 to the front row.", "Spell"),
]
CATALOG = {p.uuid: p for p in ALL}
NAMES = {(p.name, p.golden): p for p in reversed(ALL)}


def fighter(name, slot, attack=None, health=None, golden=False):
    known = NAMES[name, golden]
    return Fighter(
        known,
        known.attack if attack is None else attack,
        known.health if health is None else health,
        slot,
        frozenset(known.subtypes),
    )


def side(*fighters, treasures=(), spells=(), level=2):
    return Side(
        list(fighters),
        level,
        [NAMES[name, False] for name in treasures],
        [NAMES[name, False] for name in spells],
    )


class Watched(Fight):
    """Writes down who hits whom. Chance always takes the first option."""

    def __init__(self, ours, theirs, first=0):
        super().__init__(Cards(CATALOG), ours, theirs)
        self.first, self.blows, self.offered = first, [], []

    def pick(self, why, source, options):
        if why == "first":
            return self.first
        self.offered.append((why, list(options)))
        return options[0]

    def about_to_hit(self, attacker, target):
        us = attacker.side is self.sides[0]
        self.blows.append((us, attacker.slot, target.slot))


def board(which):
    return {f.slot: (f.name, f.attack, f.health) for f in which.alive()}


class RulesTest(unittest.TestCase):
    def test_sides_take_turns_from_left_to_right(self):
        ours = side(*(fighter("Soldier", slot, 1, 99) for slot in (0, 2, 5)))
        fight = Watched(ours, side(fighter("Soldier", 0, 1, 99)), first=1)
        fight.start()
        for _ in range(8):
            fight.turn()
        attackers = [slot for us, slot, _ in fight.blows if us]
        self.assertFalse(fight.blows[0][0])
        self.assertEqual(attackers[:4], [0, 2, 5, 0])

    def test_who_took_the_place_of_the_last_attacker_is_next(self):
        ours = side(fighter("Black Cat", 0), fighter("Soldier", 1))
        fight = Watched(ours, side(fighter("Wall", 0, 1, 99)))
        fight.start()
        fight.turn()
        self.assertEqual(board(ours)[0], ("Cat", 1, 1))
        self.assertEqual(fight.next_attacker(ours).slot, 0)

    def test_without_attack_they_pass(self):
        ours, theirs = side(fighter("Wall", 0)), side(fighter("Soldier", 0))
        fight = Watched(ours, theirs)
        fight.start()
        fight.turn()
        self.assertEqual(fight.blows, [(False, 0, 0)])
        nobody = Watched(side(fighter("Wall", 0)), side(fighter("Wall", 0)))
        self.assertIsNone(nobody.run().winner)

    def test_the_front_row_is_hit_first_except_by_flying(self):
        for name, wanted in (("Soldier", [1, 3]), ("Bird", [4, 6])):
            theirs = side(*(fighter("Wall", slot) for slot in (1, 3, 4, 6)))
            fight = Watched(side(fighter(name, 0)), theirs)
            fight.start()
            fight.turn()
            (_, options) = fight.offered[-1]
            self.assertEqual([f.slot for f in options], wanted)

    def test_ranged_is_not_hit_back(self):
        for name, left in (("Soldier", 1), ("Archer", 3)):
            ours = side(fighter(name, 0))
            fight = Watched(ours, side(fighter("Soldier", 0, 2, 9)))
            fight.start()
            fight.turn()
            self.assertEqual(ours.board[0].health, left)

    def test_the_loser_takes_level_and_survivors(self):
        ours = side(
            fighter("Archer", 0, 9), fighter("Black Cat", 5, golden=True), level=4
        )
        result = Watched(ours, side(fighter("Soldier", 0))).run()
        self.assertEqual((result.winner, result.damage, result.attacks), (0, 8, 1))

    def test_draw_when_both_die(self):
        result = Watched(side(fighter("Soldier", 0)), side(fighter("Soldier", 0))).run()
        self.assertEqual((result.winner, result.damage), (None, 0))

    def test_sandals_go_first(self):
        theirs = side(fighter("Soldier", 0), treasures=["Hermes' Sandals"])
        fight = Watched(side(fighter("Soldier", 0)), theirs, first=0)
        fight.run()
        self.assertFalse(fight.blows[0][0])

    def test_places_for_the_summoned(self):
        self.assertEqual(near(1), [1, 2, 3, 0, 5, 4, 6])
        self.assertEqual(near(5), [5, 6, 4, 2, 1, 0, 3])

    def test_the_same_seed_gives_the_same_fight(self):
        def play(seed):
            ours = side(*(fighter("Soldier", slot) for slot in range(5)))
            theirs = side(*(fighter("Archer", slot) for slot in range(4)))
            return Fight(Cards(CATALOG), ours, theirs, random.Random(seed)).run()

        self.assertEqual(play(3), play(3))
        self.assertGreater(len({play(seed) for seed in range(20)}), 1)


class BonusTest(unittest.TestCase):
    def test_a_bonus_ends_with_whoever_gives_it(self):
        # Stats at the start already include the bonus.
        ours = side(fighter("Bossy", 0), fighter("Dwarf", 1, 4, 4))
        fight = Watched(ours, side(fighter("Soldier", 0, 9, 99)), first=1)
        fight.start()
        fight.turn()
        self.assertEqual(board(ours), {1: ("Dwarf", 3, 3)})

    def test_losing_a_bonus_does_not_kill(self):
        ours = side(fighter("Bossy", 0), fighter("Dwarf", 1, 4, 1))
        ours.board[1].full = 1
        fight = Watched(ours, side(fighter("Soldier", 0, 9, 99)), first=1)
        fight.start()
        fight.turn()
        self.assertEqual(board(ours), {1: ("Dwarf", 3, 1)})

    def test_support_reaches_those_in_front(self):
        ours = side(fighter("Black Cat", 1), fighter("Mim", 4), fighter("Black Cat", 3))
        Watched(ours, side(fighter("Wall", 0))).refresh()
        self.assertEqual(ours.board[1].bonus, (3, 0))
        self.assertEqual(ours.board[3].bonus, (0, 0))

    def test_mimic_doubles_treasures(self):
        ours = side(fighter("Soldier", 0), treasures=["Orb", "Mimic"])
        Watched(ours, side(fighter("Wall", 0)))
        self.assertEqual(ours.board[0].bonus, (2, 2))

    def test_monkeys_paw_counts_the_start(self):
        for count, wanted in ((6, (5, 5)), (7, (0, 0))):
            fighters = [fighter("Soldier", slot) for slot in range(count)]
            ours = side(*fighters, treasures=["Monkey's Paw"])
            Watched(ours, side(fighter("Wall", 0)))
            self.assertEqual(ours.board[0].bonus, wanted)


class AbilitiesTest(unittest.TestCase):
    def after(self, ours, theirs, turns=1, first=0):
        fight = Watched(ours, theirs, first)
        fight.start()
        for _ in range(turns):
            fight.turn()
        return fight

    def test_last_breath_summons(self):
        for golden, wanted in ((False, 1), (True, 2)):
            ours = side(fighter("Black Cat", 2, golden=golden))
            self.after(ours, side(fighter("Wall", 0, 9, 99)))
            self.assertEqual(board(ours), {2: ("Cat", wanted, wanted)})

    def test_slay_needs_a_kill(self):
        for health, wanted in ((4, 5), (5, 4)):
            ours = side(fighter("Vain-Pire", 0, 4, 9))
            self.after(ours, side(fighter("Wall", 0, 0, health)))
            self.assertEqual(ours.board[0].attack, wanted)

    def test_baba_yaga_repeats_slay_even_for_the_dying(self):
        ours = side(fighter("Vain-Pire", 0), fighter("Baba Yaga", 4))
        self.after(ours, side(fighter("Wall", 0, 9, 1)))
        (dead,) = ours.dead
        self.assertEqual(dead.attack, 6)

    def test_court_wizard_avenges_royals_who_were_attacked(self):
        def shots(first):
            ours = side(fighter("King", 0), fighter("Court Wizard", 6))
            fight = self.after(ours, side(fighter("Soldier", 0, 9, 99)), 1, first)
            return [slot for us, slot, _ in fight.blows if us]

        self.assertEqual(shots(first=1), [6])
        self.assertEqual(shots(first=0), [0])  # died of its own attack

    def test_bonus_attacks_do_not_use_up_a_turn(self):
        ours = side(fighter("Soldier", 0), fighter("Lightning Dragon", 1))
        fight = self.after(ours, side(fighter("Wall", 0, 0, 99)))
        self.assertEqual([slot for _, slot, _ in fight.blows], [1, 0])

    def test_romeo_brings_juliet_back(self):
        ours = side(fighter("Romeo", 0), fighter("Juliet", 1))
        theirs = side(fighter("Soldier", 0, 9, 99))
        self.after(ours, theirs)
        self.assertEqual(board(ours), {1: ("Juliet", 7, 7)})  # she was not dead

        ours = side(fighter("Romeo", 0), fighter("Juliet", 1))
        fight = Watched(ours, theirs)
        fight.start()
        ours.board[1].health = 0
        fight.settle()
        fight.turn()
        self.assertEqual(board(ours), {0: ("Juliet", 14, 14)})

    def test_medusa_turns_her_target_to_stone(self):
        theirs = side(fighter("Soldier", 0, 50, 50))
        ours = side(fighter("Medusa", 0))
        self.after(ours, theirs)
        self.assertEqual(board(theirs), {0: ("Statue", 0, 3)})
        self.assertEqual(ours.board[0].health, 3)

        theirs = side(fighter("Soldier", 0, 50, 50))
        self.after(side(fighter("Medusa", 0, 1, golden=True)), theirs)
        self.assertEqual(board(theirs), {0: ("Statue", 0, 2)})

    def test_siren_copies_without_the_bonuses_of_the_other_side(self):
        theirs = side(fighter("Soldier", 0, 6, 8), treasures=["Orb", "Mimic"])
        ours = side(fighter("Southern Siren", 0, 8, 9))
        self.after(ours, theirs)
        self.assertEqual(board(ours)[1], ("Soldier", 4, 6))

    def test_donkey_summons_when_it_survives_damage(self):
        for attack, count in ((5, 2), (6, 0), (0, 1)):
            ours = side(fighter("Trojan Donkey", 0))
            self.after(ours, side(fighter("Wall", 0, attack, 99)))
            self.assertEqual(len(ours.board), count)

    def test_soltak_protects_those_behind(self):
        ours = side(fighter("Soltak Ancient", 0), fighter("Soldier", 4))
        theirs = side(fighter("Bird", 0, 9, 99), fighter("Bird", 1, 9, 99))
        self.after(ours, theirs, 1, first=1)
        self.assertEqual(ours.board[4].health, 3)

    def test_spells_and_start_abilities_come_before_the_first_attack(self):
        ours = side(fighter("Wall", 0), fighter("Ashwood Elm", 5))
        theirs = side(
            fighter("Soldier", 0), fighter("Soldier", 4), spells=["Earthquake"]
        )
        self.after(ours, theirs, 0)
        self.assertEqual(ours.board[5].attack, 8)
        self.assertEqual([f.health for f in ours.alive()], [7, 8])

    def test_names_what_it_does_not_know(self):
        self.assertEqual(unknown(side(fighter("Riddle", 0))), {"Riddle"})
        self.assertEqual(unknown(side(fighter("Romeo", 0), fighter("Mim", 4))), set())


class HeroesTest(unittest.TestCase):
    def test_mordred_brings_the_first_of_the_hand_once(self):
        ours = side(fighter("Soldier", 1), fighter("Soldier", 2))
        ours.hero = params(50, "Mordred", 2, 0, 0, "", "Hero")
        ours.hand = [fighter("King", 0, 20, 30), fighter("Wall", 1)]
        fight = Watched(ours, side(fighter("Wall", 0)))
        first = ours.fighters[0]
        first.health = 0
        fight.settle()
        self.assertEqual(board(ours)[1], ("King", 20, 30))
        self.assertEqual(ours.hand[0].name, "King")
        ours.fighters[1].health = 0
        fight.settle()
        self.assertEqual(sorted(board(ours)), [1])

    def test_mihri_strengthens_royals_by_those_upgraded(self):
        ours = side(fighter("King", 0), fighter("Soldier", 1))
        ours.hero, ours.royals = params(51, "Mihri, King Lion", 2, 0, 0, "", "Hero"), 2
        fight = Watched(ours, side(fighter("Wall", 0)))
        came = fight.summon(ours, NAMES["King", False], 2)
        self.assertEqual((came.attack, came.health), (7, 9))


class ChupacabraTest(unittest.TestCase):
    def test_summoned_monsters_have_what_it_gave_before(self):
        ours = side(fighter("Soldier", 0))
        ours.monsters, ours.spoils.monsters = 7, 1  # in earlier fights, and in this one
        fight = Watched(ours, side(fighter("Wall", 0)))
        bat = fight.summon(ours, NAMES["Bat", False], 1)
        cat = fight.summon(ours, NAMES["Cat", False], 2)
        copy = fight.summon(ours, NAMES["Bat", False], 3, (10, 4))
        self.assertEqual([f.attack for f in (bat, cat, copy)], [11, 1, 18])
        self.assertEqual((bat.health, bat.gained), (3, (0, 0)))

    def test_but_not_what_another_turns_into(self):
        ours = side(fighter("Soldier", 0))
        ours.monsters = 7
        fight = Watched(ours, side(fighter("Wall", 0)))
        bat = fight.transform(ours.fighters[0], NAMES["Bat", False])
        self.assertEqual(bat.attack, 3)


class EchowoodTest(unittest.TestCase):
    def test_gains_what_others_do(self):
        ours = side(fighter("Soldier", 0), fighter("Echowood", 5))
        fight = Watched(ours, side(fighter("Wall", 0)))
        soldier, echo = ours.fighters
        fight.give(soldier, 2, 3)
        self.assertEqual((echo.attack, echo.health, echo.full), (3, 4, 4))
        fight.give(soldier, -5, 0)  # but not what they lose
        self.assertEqual(echo.attack, 3)
        self.assertEqual(echo.gained, (0, 0))

    def test_as_much_as_they_make_of_it(self):
        ours = side(fighter("Burn Beard", 0), fighter("Echowood", 5, golden=True))
        fight = Watched(ours, side(fighter("Wall", 0)))
        fight.give(ours.fighters[0], 5, 0)
        self.assertEqual((ours.fighters[1].attack, ours.fighters[1].health), (12, 12))

    def test_two_feed_each_other_once(self):
        ours = side(fighter("Echowood", 0), fighter("Echowood", 5))
        fight = Watched(ours, side(fighter("Wall", 0)))
        fight.give(ours.fighters[0], 4, 4)
        self.assertEqual([f.attack for f in ours.fighters], [5, 5])

    def test_constant_bonuses_of_the_summoned_count(self):
        ours = side(fighter("Black Cat", 0), fighter("Echowood", 5), treasures=["Orb"])
        fight = Watched(ours, side(fighter("Wall", 0)))
        cat, echo = ours.fighters
        cat.health = 0
        fight.settle()
        self.assertEqual(ours.board[0].name, "Cat")
        self.assertEqual((echo.attack, echo.health), (2, 2))

    def test_the_round_table_sets_all_bonuses_first(self):
        wall = fighter("Wall", 0, 0, 10)
        ours = side(wall, fighter("Echowood", 1, 1, 5), treasures=["The Round Table"])
        fight = Watched(ours, side(fighter("Wall", 0)))
        fight.start()
        self.assertEqual((wall.attack, wall.health), (10, 10))
        # 10 from the wall, and the 4 it lacked at the start.
        self.assertEqual((ours.fighters[1].attack, ours.fighters[1].health), (15, 5))


class CupidTest(unittest.TestCase):
    def blows(self, *theirs):
        fight = Watched(side(fighter("Cupid", 0)), side(*theirs))
        fight.attack(fight.sides[0].fighters[0])
        return fight

    def test_the_victim_attacks_its_own_side(self):
        fight = self.blows(fighter("Soldier", 1), fighter("Wall", 2), fighter("Bossy", 5))
        self.assertEqual(fight.blows, [(True, 0, 5), (False, 5, 1)])
        soldier, _, bossy = fight.sides[1].fighters
        self.assertTrue(bossy.dead)  # 1 from Cupid, and the soldier hits back
        self.assertEqual(soldier.health, 1)

    def test_not_when_dead_alone_or_shielded(self):
        one = fighter("Soldier", 5, 3, 1)
        self.assertEqual(len(self.blows(one, fighter("Wall", 1)).blows), 1)
        self.assertEqual(len(self.blows(fighter("Soldier", 1)).blows), 1)
        guard = fighter("Soltak Ancient", 1)
        self.assertEqual(len(self.blows(guard, fighter("Soldier", 5)).blows), 1)

    def test_two_behind_a_guard_do_not_go_on_forever(self):
        guards = fighter("Soltak Ancient", 0), fighter("Soltak Ancient", 2)
        fight = Watched(side(fighter("Cupid", 0)), side(
            *guards, fighter("Cupid", 4), fighter("Cupid", 5), fighter("Cupid", 6)
        ))  # fmt: skip
        fight.run()


class MirrorTest(unittest.TestCase):
    def test_copies_a_card_without_a_plain_version(self):
        ours = side(fighter("Triply", 0, 1, 1, golden=True), treasures=["Mirror Mirror"])
        fight = Watched(ours, side(fighter("Bird", 0, 9, 9)))
        fight.run()  # the copy is a 1/1 too, so both die
        self.assertEqual([f.name for f in ours.dead], ["Triply", "Triply"])


@unittest.skipUnless(RECORDINGS and CARDS.exists(), "no recordings available")
class RecordedFightsTest(unittest.TestCase):
    """With chance as it was, fights have to go as they did."""

    def test_plays_recorded_fights_again(self):
        cards = catalog.load(CARDS)
        known = Cards(cards)
        total = same = 0
        for path in RECORDINGS:
            fights = recorded(e.message for e in load(path).events if e.from_server)
            for _, report in replay_game(fights, cards, known):
                if not report.unknown:
                    total += 1
                    same += report.problem is None
        if total < 500:
            self.skipTest("too few fights to judge")
        self.assertGreater(same / total, 0.9)


if __name__ == "__main__":
    unittest.main()
