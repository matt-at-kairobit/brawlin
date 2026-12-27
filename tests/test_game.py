import random
import unittest
from dataclasses import replace

from brawlin import catalog
from brawlin.fight import Cards, Fight
from brawlin.game import Game
from brawlin.moves import legal_moves, moves_in
from brawlin.policy import ShopPolicy
from brawlin.protocol import Zone
from brawlin.replay import recorded
from brawlin.royals import RoyalsPolicy
from brawlin.session import load
from brawlin.shop import Run, Shop, Stock, shop_from
from brawlin.shop_replay import replay, replay_fight, turns
from tests.test_capture import CATALOG as CARDS
from tests.test_capture import RECORDINGS
from tests.test_evaluate import params
from tests.test_shop import ALL as BASICS
from tests.test_shop import pair

SLAY = ["Slay"]
ALL = [
    *BASICS,
    *pair(101, "Kitty Cutpurse", 2, 9, 9, "Slay: +1 Gold", keywords=SLAY),
    *pair(102, "Ogre Princess", 3, 9, 9, "Slay: Add a card.", keywords=SLAY),
    *pair(103, "Vain-Pire", 3, 9, 9, "Slay: +1/+1 permanently.", keywords=SLAY),
    *pair(104, "Humpty Dumpty", 2, 7, 1, "Not put back together again."),
    *pair(105, "Prized Pig", 3, 0, 1, "Last Breath: +1 Gold for your opponent."),
    *pair(106, "Brave Princess", 3, 9, 9, "Quest: I Slay 3 enemies.", keywords=SLAY),
    params(110, "Secret Stash", 2, 0, 0, "When you lose.", "Treasure"),
    params(111, "Gloves of Thieving", 4, 0, 0, "Steal.", "Treasure"),
    params(112, "Wizard's Test", 2, 0, 0, "Give a character +4/+4.", "Spell"),
]
CATALOG = {p.uuid: p for p in ALL}
NOBODY = replace(next(p for p in ALL if p.name == "Nobody"), health=40)
CHARACTER, HAND, SHOP, TREASURE = (
    Zone.CHARACTER, Zone.HAND, Zone.SHOP, Zone.TREASURE,
)  # fmt: skip


class Idle:
    """Buys what it can and puts it on the board."""

    def choose(self, state, moves):
        def wanted(kind):
            return [m for m in moves if m.kind == kind]

        buys = [m for m in wanted("buy") if m.zone == CHARACTER]
        free = [m for m in buys if m.slot not in state.board]
        return (wanted("pick") or free or wanted("end turn"))[0]


class AfterFightTest(unittest.TestCase):
    def setUp(self):
        self.stock, self.cards = Stock(CATALOG), Cards(CATALOG)
        self.shop, self.foe = self.start(1), self.start(2)

    def start(self, seed):
        shop = Shop(self.stock, NOBODY, random.Random(seed))
        shop.next_round()
        return shop

    def put(self, name, zone=CHARACTER, slot=0, shop=None, golden=False):
        shop = shop or self.shop
        known = next(p for p in ALL if p.name == name and p.golden == golden)
        return shop.add(known, zone, slot)

    def fight(self):
        sides = self.shop.side(), self.foe.side()
        result = Fight(self.cards, *sides, random.Random(1)).run()
        for index, shop in enumerate((self.shop, self.foe)):
            won = None if result.winner is None else result.winner == index
            shop.fought(sides[index], sides[1 - index], won, result.damage)
            shop.next_round()
        return result

    def test_the_loser_takes_the_damage(self):
        self.put("Giant")
        result = self.fight()
        self.assertEqual(result.winner, 0)
        self.assertEqual(self.shop.health, 40)
        self.assertEqual(self.foe.health, 40 - result.damage)

    def test_the_dead_are_back_and_damage_is_healed(self):
        ours, theirs = self.put("Giant"), self.put("Ogre", shop=self.foe)
        self.fight()
        self.assertEqual(self.shop.stats()[ours.id], (9, 9))
        self.assertEqual(self.foe.stats()[theirs.id], (6, 6))

    def test_lasting_gains_stay(self):
        pire = self.put("Vain-Pire")
        self.put("Pig", shop=self.foe)
        self.fight()
        self.assertEqual(self.shop.stats()[pire.id], (10, 10))

    def test_humpty_dumpty_is_gone_for_good(self):
        humpty = self.put("Humpty Dumpty")
        self.put("Titan", shop=self.foe)
        self.fight()
        self.assertNotIn(humpty.id, self.shop.items)

    def test_gold_from_a_fight_comes_with_the_next_round(self):
        self.put("Kitty Cutpurse")
        self.put("Prized Pig", shop=self.foe)
        self.fight()
        self.assertEqual(self.shop.gold, 3 + 1 + 1)  # Slay and the pig's last breath
        self.assertEqual(self.foe.gold, 3)
        self.fight()
        self.assertEqual(self.shop.gold, 4 + 1 + 1)  # and not twice

    def test_a_card_from_a_fight_goes_to_the_hand(self):
        self.put("Ogre Princess")
        self.put("Pig", shop=self.foe)
        self.fight()
        self.assertEqual(len(self.shop.zone(HAND)), 1)

    def test_with_no_room_it_waits_in_the_shop_for_free(self):
        self.put("Ogre Princess")
        names = ["Titan", "Giant", "Ogre"]
        for slot in range(1, 7):
            self.put(names[slot % 3], slot=slot, golden=True)
        for slot in range(4):
            self.put("Elf", HAND, slot, golden=True)
        self.put("Pig", shop=self.foe)
        side = self.shop.side()
        side.spoils.recruits.append(0)
        self.shop.fought(side, self.foe.side(), True)
        self.shop.next_round()
        self.assertEqual(self.shop.cost(self.shop.zone(SHOP)[6]), 0)

    def test_thieves_copy_the_first_to_die(self):
        self.put("Giant")
        self.put("Gloves of Thieving", TREASURE)
        self.put("Pig", shop=self.foe).give(1, 2)
        self.fight()
        stolen = self.shop.zone(HAND)[0]
        self.assertEqual((stolen.name, stolen.attack, stolen.health), ("Pig", 4, 5))

    def test_a_treasure_that_pays_once_for_a_loss(self):
        stash = self.put("Secret Stash", TREASURE)
        self.put("Giant", shop=self.foe)
        result = self.fight()
        self.assertEqual(self.shop.health, 40 - result.damage + 3)
        self.assertEqual(self.shop.gold, 3 + 3)
        self.assertNotIn(stash.id, self.shop.items)

    def test_some_bonuses_only_stay_after_a_win(self):
        for name, foe, stays in (("Titan", "Cat", 4), ("Cat", "Titan", 0)):
            with self.subTest(name):
                self.setUp()
                item = self.put(name)
                self.put(foe, golden=True, shop=self.foe)
                item.give(4, 4, lasting=False)
                item.if_won = 4, 4
                before = item.attack
                self.fight()
                self.assertEqual(item.attack, before + stays)

    def test_a_quest_finished_in_a_fight(self):
        brave = self.put("Brave Princess")
        self.put("Titan", slot=1, golden=True)
        brave.counter = 1
        self.put("Cat", shop=self.foe)
        sides = self.shop.side(), self.foe.side()
        sides[0].fighters[0].quest = 0
        self.shop.fought(*sides, True)
        self.shop.next_round()
        self.assertTrue(brave.golden)
        self.assertIsNotNone(self.shop.state.choice)


class TimeTest(unittest.TestCase):
    def test_a_round_has_time_for_so_many_moves(self):
        found = [moves_in(number) for number in (1, 2, 7, 8, 20)]
        self.assertEqual(found, [35, 45, 90, 90, 90])

    def test_every_move_counts_and_a_new_round_starts_again(self):
        shop = Shop(Stock(CATALOG), None, random.Random(1))
        for number in (1, 2):
            shop.next_round()
            self.assertEqual(shop.state.moves_left, moves_in(number))
            for count in range(1, 4):
                lock = next(
                    m for m in legal_moves(shop.state, CATALOG) if m.kind == "lock"
                )
                shop.apply(lock)
                self.assertEqual(shop.state.moves_left, moves_in(number) - count)
        self.assertEqual(shop_from(shop.state, shop.stock).moves_left, moves_in(2) - 3)
        shop.state.moves_left = None  # as in a state from the server
        self.assertEqual(shop_from(shop.state, shop.stock).moves_left, moves_in(2))

    def test_players_that_follow_rules_end_their_turn_in_time(self):
        for kind in (ShopPolicy, RoyalsPolicy):
            shop = Shop(Stock(CATALOG), None, random.Random(1))
            shop.run.next_gold = 1000
            shop.next_round()
            policy, count = kind(CATALOG, random.Random(1)), 0
            while shop.moves_left and not shop.done:
                moves = legal_moves(shop.state, CATALOG)
                shop.apply(policy.choose(shop.state, moves))
                count += 1
            self.assertTrue(shop.done)
            self.assertGreater(count, moves_in(1) // 2)


class GameTest(unittest.TestCase):
    def game(self, seed=1, players=8):
        stock, cards = Stock(CATALOG), Cards(CATALOG)
        bots = [Idle() for _ in range(players)]
        rng = random.Random(seed)
        return Game(stock, cards, bots, rng, [NOBODY] * players)

    def test_plays_to_the_last_one(self):
        game = self.game()
        order = game.play()
        self.assertEqual([seat.place for seat in order], list(range(1, 9)))
        self.assertTrue(order[0].alive)
        self.assertFalse(any(seat.alive for seat in order[1:]))
        self.assertGreater(order[0].shop.health, 0)
        rounds = [seat.out for seat in order[1:]]
        self.assertEqual(rounds, sorted(rounds, reverse=True))

    def test_the_same_seed_gives_the_same_game(self):
        def places(seed):
            return [s.shop.state.me for s in self.game(seed).play()]

        self.assertEqual(places(3), places(3))

    def test_everyone_meets_everyone_first(self):
        game = self.game()
        met = {seat: [] for seat in game.seats}
        for game.round in range(1, 8):
            for one, other in game.pairs():
                met[one].append(other)
                met[other].append(one)
        for seat, others in met.items():
            self.assertEqual(set(others), set(game.seats) - {seat})
            self.assertEqual(len(others), 7)

    def test_an_odd_number_fights_the_last_one_out(self):
        game = self.game()
        game.round = 9
        game.seats[0].out, game.seats[1].out, game.seats[2].out = 6, 8, 7
        pairs = game.pairs()
        self.assertEqual(len(pairs), 3)
        ghosts = [other for _, other in pairs if not other.alive]
        self.assertEqual(ghosts, [game.seats[1]])
        self.assertTrue(all(one.alive for one, _ in pairs))

    def test_those_who_met_long_ago_meet(self):
        game = self.game(players=4)
        game.round = 9
        a, b, c, d = game.seats
        out = Game(game.stock, game.cards, [Idle(), Idle()], heroes=[NOBODY] * 2)
        game.order = [*game.order, *out.seats]
        for seat in out.seats:
            seat.out = 5
        for one, other, when in ((a, b, 8), (c, d, 8), (a, c, 7), (b, d, 7)):
            one.met[other] = other.met[one] = when
        pairs = {frozenset(pair) for pair in game.pairs()}
        self.assertEqual(pairs, {frozenset((a, d)), frozenset((b, c))})

    def test_a_copy_goes_its_own_way(self):
        def look(game):
            return [
                (seat.out, seat.shop.health, seat.shop.gold, sorted(seat.shop.items))
                for seat in game.seats
            ]

        game, same = self.game(), self.game()
        for _ in range(4):
            game.play_round()
            same.play_round()
        before = look(game)
        others = [Idle() for _ in game.seats]
        copies = [game.copy(others, random.Random(5)) for _ in range(2)]
        copy = copies[0]
        self.assertEqual((look(copy), copy.round, copy.fights), (before, 4, []))
        self.assertEqual([seat.player for seat in copy.seats], others)
        self.assertIs(copy.stock, game.stock)
        self.assertTrue(all(met in copy.seats for met in copy.seats[0].met))
        ends = [[seat.shop.state.me for seat in one.play()] for one in copies]
        self.assertEqual(ends[0], ends[1])
        # The first game does not notice.
        self.assertEqual(look(game), before)
        game.play()
        same.play()
        self.assertEqual(look(game), look(same))

    def test_health_ranks_those_out_in_the_same_round(self):
        game = self.game(players=4)
        for seat, out, health in zip(game.seats, (3, 5, 5, None), (0, -9, -2, 4)):
            seat.out, seat.shop.health = out, health
        a, b, c, d = game.seats
        self.assertEqual(game.places(), [d, c, b, a])

    def test_needs_an_even_number(self):
        with self.assertRaises(ValueError):
            self.game(players=3)


@unittest.skipUnless(CARDS.exists(), "no card catalog available")
class RealCardsTest(unittest.TestCase):
    def test_eight_bots_play_a_whole_game(self):
        cards = catalog.load(CARDS)
        stock, known = Stock(cards), Cards(cards)
        for seed in range(3):
            with self.subTest(seed=seed):
                bots = [
                    (ShopPolicy, RoyalsPolicy)[n % 2](cards, random.Random(n))
                    for n in range(8)
                ]
                game = Game(stock, known, bots, random.Random(seed))
                order = game.play()
                self.assertEqual([seat.place for seat in order], list(range(1, 9)))
                self.assertLessEqual(len(game.alive), 1)


@unittest.skipUnless(RECORDINGS and CARDS.exists(), "no recordings available")
class RecordedRoundsTest(unittest.TestCase):
    """After a recorded turn and fight, the next turn has to start as it did."""

    def test_fights_change_the_next_round_as_recorded(self):
        cards = catalog.load(CARDS)
        stock, known = Stock(cards), Cards(cards)
        same = total = 0
        for path in RECORDINGS[::4]:
            messages = [e.message for e in load(path).events if e.from_server]
            fights = {fight.round: fight for fight in recorded(messages)}
            run, last = Run(), None  # the turn before, and our shop at its end
            for turn in turns(messages):
                number = turn[0]["round"]
                if last and last[0] == number - 1 and number - 1 in fights:
                    try:
                        found = replay_fight(last[1], fights[number - 1], turn, known)
                    except StopIteration:  # a turn where nothing was done
                        found = None
                    if found is not None:
                        total += 1
                        same += not found
                shop = returned(replay(turn, stock, run))
                last = (number, shop) if shop and not shop.picks else None
        if total < 100:
            self.skipTest("too few rounds to judge")
        self.assertGreater(same / total, 0.85)


def returned(generator):
    """What a generator returns in the end."""
    while True:
        try:
            next(generator)
        except StopIteration as end:
            return end.value


if __name__ == "__main__":
    unittest.main()
