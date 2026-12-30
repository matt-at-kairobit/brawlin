import random
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev
from unittest import mock

from brawlin import catalog
from brawlin.fast import LIBRARY, Engine
from tests.test_capture import CATALOG as CARDS

try:
    import numpy as np

    from brawlin import self_play
    from brawlin.builds import LONGEST, Build
    from brawlin.fast_game import FastGame
    from brawlin.fast_player import Turn
    from brawlin.game import playable
    from brawlin.learned import KINDS, TRAINED, favourite, shipped
    from brawlin.placing import standing, units
    from brawlin.self_play import Decisions, Match, Record, few
    from brawlin.shop import Stock
    from brawlin.specialist import Special
    from brawlin.themes import Gift, Gifts
    from brawlin.tokens import AT, PLAYER, about, tokens
    from brawlin.tokens import KINDS as THINGS

    KIND_BOARD = THINGS.index("board")
except ImportError:
    np = None
try:
    import torch

    from brawlin import player_training
    from brawlin.player import Player
    from brawlin.value import Judge, Size
except ImportError:
    torch = None

READY = LIBRARY.exists() and CARDS.exists()


class Stand:
    """Stands in for a network: plain rules on what it is shown."""

    def __init__(self):
        self.asked = []

    def values(self, positions):
        self.asked.append(len(positions))
        return np.array([seen.player.sum() / 1000 for seen in positions])

    def decide(self, decisions):
        self.asked.append(len(decisions))
        rows = np.split(decisions.options, np.cumsum(decisions.counts)[:-1])
        found = [np.exp(row.sum(1) % 5) * (row[:, 0] != 0) + 0.1 for row in rows]
        return [(one / one.sum()).astype(np.float32) for one in found]


@unittest.skipIf(np is None, "no numpy")
@unittest.skipUnless(READY, "no engine or no card catalog")
class SelfPlayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        self_play.prepare(CARDS, {}, "cpu")
        cls.engine = self_play._mind.engine

    def setUp(self):
        self.stand = Stand()
        nets = {"player": self.stand, "network": self.stand}
        patch = mock.patch.dict(self_play._nets, nets)
        patch.start()
        self.addCleanup(patch.stop)

    def test_every_option_is_about_the_right_cards(self):
        cards, names = list(self.engine.catalog.values()), shipped(TRAINED).names
        kinds = set()
        for seed in range(3):
            game = FastGame(self.engine, seed)
            turns = [Turn(self_play._mind) for _ in range(8)]
            while waiting := game.waiting:
                shop, turn = game.shop(waiting[0]), turns[waiting[0]]
                if not turn.ending(shop):
                    view = turn.think(shop).view
                    seen = tokens(shop.state(), shop.shown(), self.engine)
                    rows = about(turn.options(shop), seen)
                    ways = view.options[:, : len(KINDS)].argmax(1)
                    self.assertEqual(rows[:, 0].tolist(), ways.tolist())
                    for at, wanted in ((1, view.cards), (2, view.targets)):
                        for row, number in zip(rows[:, at], wanted, strict=True):
                            name = None
                            if row:
                                name = cards[seen.things[row - 1][AT["card"]] - 1].name
                            if name in names or number:
                                self.assertEqual(name, names[number])
                    kinds |= {KINDS[way] for way in ways}
                game.apply(waiting[0], turn.choose(shop))
        self.assertEqual(kinds, set(KINDS) - {"skip"} | kinds & {"skip"})

    def test_the_favourite_is_that_of_the_small_network(self):
        shop, turn = FastGame(self.engine, 1).shop(0), Turn(self_play._mind)
        thought = turn.think(shop)
        rows = np.array(turn.options(shop))
        rng = np.random.default_rng(0)
        for _ in range(50):
            chances = rng.dirichlet(np.ones(len(rows)))
            self.assertEqual(
                self_play.best_kind(rows, chances), favourite(thought.view, chances)
            )

    def test_the_old_search_chooses_as_the_look_ahead_does(self):
        rng = random.Random(1)
        for _ in range(200):
            rows = [[rng.gauss(n / 8, 1) for _ in range(16)] for n in range(3)]
            best, lead = 0, 0.0
            for n in (1, 2):
                ahead = [a - b for a, b in zip(rows[n], rows[0], strict=True)]
                if mean(ahead) > max(stdev(ahead) / 4, lead):
                    best, lead = n, mean(ahead)
            self.assertEqual(self_play.chosen(np.array(rows)), best)

    def test_a_network_places_the_characters(self):
        """Also at the ends of the search, but only for those who have one."""

        class Backwards:
            boards = 0

            def choose(self, players, things):
                self.boards += len(players)
                here = (things[:, :7, 0] == KIND_BOARD) & (things[:, :7, 1] > 0)
                return np.array([
                    [*range(count)][::-1] + [-1] * (7 - count) for count in here.sum(1)
                ])  # fmt: skip

        class Buyer:
            def decide(self, decisions):
                likes = dict.fromkeys(range(len(KINDS)), 0.01)
                likes |= {KINDS.index(kind): n for n, kind in
                          enumerate(("end turn", "buy", "play", "pick"), 1)}  # fmt: skip
                rows = np.split(decisions.options, np.cumsum(decisions.counts)[:-1])
                found = [np.array([10.0 ** likes[k] for k in row[:, 0]]) for row in rows]
                return [(one / one.sum()).astype(np.float32) for one in found]

            def values(self, positions):
                return np.zeros(len(positions))

        placer, buyer, seen = Backwards(), Buyer(), {"player": [], "searcher": [], "champion": []}

        def watch(match, round, shop):
            board = units(shop)
            backwards = [*range(len(board))][::-1] + [-1] * (7 - len(board))
            if len(board) > 1:
                same = standing(board).tolist() == backwards
                seen[match.sides[0]].append(same)

        for side in seen:
            nets = {"player": buyer, "champion": buyer, "placer": placer}
            with mock.patch.dict(self_play._nets, nets):
                self_play.play([Match(1, [side] * 8)], watch=watch)
        self.assertGreater(np.mean(seen["player"]), 0.95)
        self.assertGreater(np.mean(seen["searcher"]), 0.95)
        self.assertLess(np.mean(seen["champion"]), 0.2)
        self.assertGreater(placer.boards, len(seen["player"]) + len(seen["searcher"]))

    def test_which_networks_are_needed(self):
        files = {"player": __file__, "champion": "no.pt", "placer": None}
        self.assertEqual(self_play.needed(["player"], files), {"player": __file__})
        files |= {"placer": __file__, "champion placer": "no.pt"}
        found = self_play.needed(["searcher", "trained"], files)
        self.assertEqual(list(found), ["placer", "player"])
        with self.assertRaisesRegex(FileNotFoundError, "there is no no.pt"):
            self_play.needed(["champion"], files)

    def test_what_a_search_finds_makes_options_likelier(self):
        before = np.array([0.5, 0.3, 0.15, 0.05, 0.0])
        same = self_play.improved(before, [0, 1, 2], np.ones((3, 4)))
        self.assertTrue(np.allclose(same, before))
        values = np.array([[0.0, 0.0], [0.1, 0.1], [0.0, 0.0]])
        new = self_play.improved(before, [0, 1, 2], values)
        self.assertGreater(new[1], 0.9)
        self.assertAlmostEqual(new[0] / new[2], 0.5 / 0.15)
        self.assertAlmostEqual(new.sum(), 1)
        # One it thought impossible can still win.
        new = self_play.improved(before, [0, 4], np.array([[0.0], [0.2]]))
        self.assertEqual(new.argmax(), 4)
        big = self_play.improved(before, [0, 1], np.array([[-99.0], [99.0]]))
        self.assertTrue(np.isfinite(big).all())

    def test_a_search_tries_the_likely_and_one_other(self):
        chances = np.array([0.01, 0.6, 0.2, 0.01, 0.15, 0.03])
        for seed in range(20):
            tried = self_play.tries(chances, 1, random.Random(seed))
            self.assertEqual(tried[:4], [1, 2, 4, 5])
            self.assertEqual(len(tried), 5)
            self.assertIn(tried[4], (0, 3))
        tried = self_play.tries(np.array([0.9, 0.1]), 0, random.Random(1))
        self.assertEqual(tried, [0, 1])

    def test_the_one_by_chance_is_a_liked_one_if_there_is_any(self):
        chances = np.array([0.9, 0.05, 0.01, 0.02, 0.01, 0.01])
        for seed in range(20):
            rng = random.Random(seed)
            self.assertEqual(self_play.tries(chances, 0, rng, [1, 4])[-1], 4)
            self.assertIn(self_play.tries(chances, 0, rng, [1])[-1], (2, 4, 5))

    def test_games_together_go_as_they_do_alone(self):
        sides = ["searcher", "player", "network", "trained"] * 2
        with mock.patch.object(self_play, "SEARCHED", 0.1):
            together = [Match(1, sides), Match(2, sides)]
            both = self_play.play(together, Record("searcher"))
            self.assertGreater(max(self.stand.asked), 24)  # of more than one player
            alone = [Match(1, sides), Match(2, sides)]
            parts = [self_play.play([match], Record("searcher")) for match in alone]
        self.assertEqual(together, alone)
        self.assertEqual(sorted(together[0].standing), list(range(8)))
        self.assertEqual(set(together[0].looked), {"searcher", "network"})
        self.assertEqual(len(both), sum(map(len, parts)))
        self.assertAlmostEqual(both.chances.sum(), len(both), 3)

    def test_a_search_uses_the_settings_it_got(self):
        self.addCleanup(self_play.prepare, CARDS, {}, "cpu")
        self_play.prepare(CARDS, {}, "cpu", 7, 3.0)
        self_play._nets["player"] = self.stand
        self.assertNotEqual(7, self_play.TRIES)
        seen, ends, improved = set(), self_play._search.ends, self_play.improved

        def counted(turn, shop, worlds, tried, **rest):
            seen.add(("worlds", len(worlds)))
            return ends(turn, shop, worlds, tried, **rest)

        def weighed(chances, tried, values, beta):
            seen.add(("beta", beta))
            return improved(chances, tried, values, beta)

        with (
            mock.patch.object(self_play._search, "ends", counted),
            mock.patch.object(self_play, "improved", weighed),
            mock.patch.object(self_play, "SEARCHED", 0.1),
        ):
            self_play.play([Match(1, ["searcher"] + ["trained"] * 7)])
        self.assertEqual(seen, {("worlds", 7), ("beta", 3.0)})

    def test_trained_players_play_as_the_engine_lets_them(self):
        whole = FastGame(self.engine, 5)
        self_play._mind.finish(whole)
        match = Match(5, ["trained"] * 8)
        self_play.play([match])
        self.assertEqual(match.standing, whole.standing)

    def test_the_critic_through_the_other_way_plays_the_same(self):
        """Asking for the ends, and judging those, is the same as asking for values."""
        search, known = self_play._search, []
        ends = search.ends

        def judged(turn, shop, worlds, tried, **_):
            found, values = (f(turn, shop, worlds, tried) for f in (ends, search.values))
            for row, numbers in zip(found, values, strict=True):
                known.extend(numbers[[not isinstance(end, float) for end in row]])
            return found

        def answer(positions):
            self.assertEqual(len(positions), len(known))
            values = np.array(known)
            known.clear()
            return values

        rest = ["trained"] * 7
        one, other = (Match(4, [side, *rest]) for side in ("network", "critic"))
        with mock.patch.object(search, "ends", judged):
            self.stand.values = answer
            self_play.play([one])
        self_play.play([other])
        self.assertEqual(one.standing, other.standing)
        self.assertEqual(list(one.looked.values()), list(other.looked.values()))

    def test_decisions_know_what_to_learn(self):
        found, matches = self_play.copying([1, 2], 0.2)
        self.assertEqual(found.counts.sum(), len(found.options))
        self.assertEqual(set(found.positions.games), {1, 2})
        places, rounds = found.positions.places, found.positions.rounds
        self.assertEqual(set(places), set(range(1, 9)))
        self.assertTrue((places[rounds == rounds.max()] <= 4).all())
        some = found.take(np.array([7, 0, 7]))
        ends = np.cumsum(found.counts)
        rows = found.options[ends[6] : ends[7]]
        self.assertTrue(np.array_equal(some.options[: len(rows)], rows))
        self.assertTrue(np.allclose(np.add.reduceat(some.chances, [0]), 3))
        self.assertEqual(len(Decisions.joined([some, found])), len(found) + 3)

    def test_few_decisions_know_how_a_game_ended(self):
        cast = ["searcher"] * 2 + ["player"] + ["trained"] * 5
        with mock.patch.object(self_play, "SEARCHED", 0.1):
            whole, _ = self_play.improving([1, 2], cast)
            found, _ = self_play.improving([1, 2], cast, each=3)
        self.assertTrue((whole.positions.places > 0).all())
        self.assertTrue(np.array_equal(whole.chances, found.chances))
        told = found.positions.places > 0
        self.assertTrue(
            np.array_equal(whole.positions.places[told], found.positions.places[told])
        )
        self.assertEqual(self.seats(found.take(np.flatnonzero(told))), [3] * 4)
        self.assertFalse(found.ending(False).positions.places.any())

    def test_quick_games_are_about_the_player(self):
        cast = ["player"] * 6 + ["trained"] * 2
        found, matches = self_play.quick([3, 4], cast, each=2)
        self.assertEqual(self.seats(found), [2] * 12)
        for match in matches:
            here = found.positions.places[found.positions.games == match.seed]
            mine = match.places[np.array(match.sides) == "player"]
            self.assertEqual(set(here), set(mine))
        again, _ = self_play.quick([3, 4], cast, each=2)
        self.assertTrue(np.array_equal(found.options, again.options))
        other, _ = self_play.quick([3, 4], cast, each=2, loose=500)
        self.assertFalse(np.array_equal(found.options, other.options))

    def test_some_players_get_a_board_on_the_way(self):
        gifts = Gifts({1: Gift("royals", 7), 4: Gift("dwarves", level=5, whole=True)})
        with mock.patch.object(self_play, "plan", return_value=gifts) as asked:
            (match,) = self_play._matches([3], ["trained"] * 8, "trained")
        asked.assert_called_once_with(3, list(range(8)), "")
        kept, real = [], self_play._kept
        with mock.patch.object(
            self_play, "_kept", lambda going: kept.extend(going.kept) or real(going)
        ):
            found = self_play.play([match], Record("trained"))
        self.assertEqual(match.given, gifts.gifts)
        rounds, places = found.positions.rounds, found.positions.places
        seats = np.array([one[0] for one in kept])
        levels = found.positions.player[:, PLAYER.index("level")]
        # Those who got something could not know before. The others may learn from it all.
        for seat, late in ((1, rounds >= 7), (4, levels >= 5)):
            self.assertTrue((places[(seats == seat) & (rounds < 7)] == 0).all())
            self.assertTrue((places[seats == seat] > 0).any())
            self.assertFalse((places[(seats == seat) & ~late]).any())
        self.assertTrue((places[(seats != 1) & (seats != 4)] > 0).all())
        chosen = few(found.positions, 2, 1)
        self.assertEqual(self.seats(found.take(np.flatnonzero(chosen))), [2] * 8)

    def test_who_goes_for_a_build_teaches_only_what_comes_after(self):
        cast, met = ["trained"] * 8, Counter()
        for seed in range(12):
            gifts = Gifts(builds={2: "scam", 5: "faeries"})
            with mock.patch.object(self_play, "plan", return_value=gifts):
                (match,) = self_play._matches([seed], cast, "trained")
            kept, real = [], self_play._kept
            with mock.patch.object(
                self_play, "_kept", lambda going: kept.extend(going.kept) or real(going)
            ):
                found = self_play.play([match], Record("trained"))
            seats = np.array([one[0] for one in kept])
            rounds, places = found.positions.rounds, found.positions.places
            for seat in (2, 5):
                mine, since = seats == seat, match.committed.get(seat)
                if since is None:
                    met["never"] += 1
                    self.assertTrue((places[mine] > 0).all())
                    continue
                until = match.free.get(seat, 99)
                met["free" if seat in match.free else "until the end"] += 1
                self.assertLess(until - since, LONGEST) if until < 99 else None
                self.assertFalse(places[mine & (rounds <= until)].any())
                self.assertTrue((places[mine & (rounds > until)] > 0).all())
            self.assertTrue((places[(seats != 2) & (seats != 5)] > 0).all())
        self.assertGreater(met["free"], 0, met)

    def test_a_specialist_learns_that_its_build_counts_for_more(self):
        cast, seeds = ["player"] * 4 + ["trained"] * 4, [3, 4]
        plain, _ = self_play.quick(seeds, cast, each=2)
        made = iter([(6, 7, 1), (0, 7, 0)] * 10_000)
        with mock.patch.object(self_play.builds, "count", lambda *_: next(made)):
            found, matches = self_play.quick(
                seeds, cast, each=2, special=Special("dwarves", 2.0)
            )
        # The games and what is kept of them stay the same: only the places change.
        self.assertTrue(np.array_equal(plain.options, found.options))
        wanted = []
        for game, place in zip(plain.positions.games, plain.positions.places, strict=True):
            (match,) = [match for match in matches if match.seed == game]
            seat = match.standing[place - 1]
            self.assertIn(seat, match.built)
            wanted.append(max(1, place - 2 * (match.built[seat][0] == 6)))
        self.assertEqual(found.positions.places.tolist(), wanted)
        self.assertNotEqual(wanted, plain.positions.places.tolist())
        without, _ = self_play.quick(seeds, cast, each=2, special=Special("dwarves"))
        self.assertTrue(np.array_equal(without.positions.places, plain.positions.places))

    def test_a_specialist_only_gets_boards_of_its_build(self):
        matches = self_play._matches(
            range(30), player_training.SPECIAL_CAST, "searcher", Special("treants", 1.0)
        )
        names = Counter()
        for match in matches:
            names.update(gift.name for gift in match.gifts.gifts.values())
            names.update(match.gifts.builds.values())
        self.assertEqual(names, {"treants": 90})

    def test_a_push_is_learned_as_far_as_the_search_agrees(self):
        asked, real = [], self_play.improved
        special = Special("treants", 2.0, 8.0)
        cast = ["searcher"] + ["trained"] * 7
        with mock.patch.object(
            self_play, "plan", lambda seed, seats, only: Gifts(builds={seats[0]: only})
        ):
            (match,) = self_play._matches([5], cast, "searcher", special)
        pushed, pull = [], self_play._pulled

        def note(*all):
            found = pull(*all)
            pushed.append(found)
            return found

        def improve(chances, *rest):
            asked.append((chances, pushed[-1]))
            return real(chances, *rest)

        with (
            mock.patch.object(self_play, "_pulled", note),
            mock.patch.object(self_play, "improved", improve),
        ):
            found = self_play.play([match], Record("searcher"))
        some = [(chances, wanted) for chances, wanted in asked if wanted is not None]
        self.assertTrue(some)
        for chances, wanted in some:
            np.testing.assert_allclose(chances, wanted, atol=1e-6)
        self.assertEqual(len(found), len(asked))

    def test_a_specialist_stays_with_what_it_got_while_there_is_a_bonus(self):
        whole = Gift("dwarves", level=5, whole=True)
        gifts = Gifts({1: whole, 4: whole}, {6: "dwarves"}, tuple(range(8)))
        dwarves = Counter()
        for bonus in (2.0, 0.0):
            for seed in range(4):
                special = Special("dwarves", bonus, bonus * 4)
                with mock.patch.object(self_play, "plan", return_value=gifts):
                    (match,) = self_play._matches([seed], ["player"] * 8, "player", special)
                kept, real = [], self_play._kept
                with mock.patch.object(
                    self_play, "_kept", lambda going: kept.extend(going.kept) or real(going)
                ):
                    found = self_play.play([match], Record("player"))
                self.assertEqual(set(match.builds), {1, 4, 6} if bonus else set())
                self.assertFalse(match.free)
                for seat, since in match.committed.items():
                    mine = np.array([one[0] for one in kept]) == seat
                    late = mine & (found.positions.rounds > since)
                    # It hears how that ended, and with a gift only what came after.
                    known = found.positions.places[late] > 0
                    self.assertTrue(known.any() if seat in match.given else known.all())
                self.assertTrue(all(since >= 4 for since in match.committed.values()))
                self.assertEqual(bool(match.committed), bool(bonus))
                # And every choice is one to learn.
                self.assertTrue(all(one[3].sum() > 0.99 for one in kept))
                for seat in match.given:
                    dwarves[bonus] += match.built[seat][0]
        self.assertGreater(dwarves[2.0], dwarves[0.0])

    def test_who_never_grows_up_gets_spells(self):
        engine = self_play._mind.engine
        names = {card.name: card for card in playable(Stock(engine.catalog))}
        pants = names.pop("Peter Pants")
        others = [names[name] for name in sorted(names)][:7]
        gifts = Gifts({0: Gift("dwarves", 5)}, {3: "scam"}, tuple(range(8)))
        match = Match(1, ["trained"] * 8, gifts=gifts)
        heroes = [*others[:3], pants, *others[3:]]
        self_play.play([match], deal=lambda one: FastGame(engine, one.seed, heroes))
        self.assertFalse(match.builds)
        self.assertEqual(match.gifts.gifts[3].name, "spells")
        self.assertEqual(match.gifts.gifts[0].name, "dwarves")
        self.assertEqual(match.given[3], match.gifts.gifts[3])

    def test_games_without_gifts_stay_as_they_were(self):
        cast = ["player"] * 6 + ["trained"] * 2
        found, matches = self_play.quick([3], cast, each=2)
        self.assertFalse(matches[0].gifts or matches[0].given)
        later = Gifts({0: Gift("dwarves", 99)})  # the game is over by then
        with mock.patch.object(self_play, "plan", return_value=later):
            again, (match,) = self_play.quick([3], cast, each=2, themes=True)
        self.assertFalse(match.given)
        self.assertTrue(np.array_equal(found.options, again.options))
        self.assertTrue(np.array_equal(found.positions.places, again.positions.places))

    def seats(self, found):
        """How many decisions there are of each player in each game."""
        ends = zip(found.positions.games, found.positions.places, strict=True)
        return sorted(Counter(ends).values())

    def test_a_broken_game_does_not_stop_the_others(self):
        real = self_play._round

        def broken(going, *rest):
            if going.match.seed == 1 and going.game.table().round == 4:
                raise RuntimeError("a rule")
            return (yield from real(going, *rest))

        with mock.patch.object(self_play, "_round", broken):
            found, matches = self_play.copying([1, 2], 0.2)
        self.assertEqual([bool(match.standing) for match in matches], [False, True])
        self.assertEqual(set(found.positions.games), {2})


@unittest.skipIf(np is None or torch is None, "no torch")
@unittest.skipUnless(READY, "no engine or no card catalog")
class PlayerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        self_play.prepare(CARDS, {}, "cpu")
        cls.engine = self_play._mind.engine
        cls.found, _ = self_play.copying([1], 0.1)
        cls.player = Player.new(cls.engine, Size(32, 2, 4))
        for layer in (cls.player.network.score, cls.player.network.places):
            torch.nn.init.normal_(layer.weight)  # so that it has opinions

    def test_it_starts_with_what_the_value_network_knows(self):
        judge = Judge.new(self.engine, Size(32, 2, 4))
        torch.nn.init.normal_(judge.network.places.weight)
        player = Player.after(judge, self.engine)
        positions = self.found.positions
        self.assertTrue(np.allclose(player.values(positions), judge.values(positions)))
        # Whatever may be done does not change what a position is worth.
        from brawlin.player import filled

        *inputs, _ = filled(self.found)
        _, places = player.network.decide(*inputs)
        alone = player.network(*inputs[:3])
        self.assertTrue(torch.allclose(places, alone, atol=1e-5))
        for one in player.decide(self.found):
            self.assertTrue(np.allclose(one, 1 / len(one)))  # no opinion yet

    def test_company_and_order_do_not_matter(self):
        together = self.player.decide(self.found)
        for n in (0, 9):
            one = self.found.take(np.array([n]))
            alone = self.player.decide(one)[0]
            self.assertTrue(np.allclose(alone, together[n], atol=1e-5))
            order = np.random.default_rng(n).permutation(len(one.options))
            mixed = Decisions(
                one.positions, one.options[order], one.counts, one.chances[order]
            )
            self.assertTrue(
                np.allclose(self.player.decide(mixed)[0], together[n][order], atol=1e-5)
            )

    def test_it_matters_which_card_and_which_target(self):
        for column in (0, 1, 2):
            one = self.found.take(np.array([5]))
            options = one.options.copy()
            options[0, column] += 1
            other = Decisions(one.positions, options, one.counts, one.chances)
            self.assertFalse(
                np.allclose(self.player.decide(one)[0], self.player.decide(other)[0])
            )

    def test_it_learns_and_can_be_kept(self):
        player = Player.new(self.engine, Size(32, 1, 4))
        steps = torch.optim.AdamW(player.network.parameters(), 3e-3)
        first = player.study(self.found, steps)
        for _ in range(80):
            last = player.study(self.found, steps)
        self.assertLess(last["choices"], first["choices"] / 2)
        self.assertLess(last["places"], first["places"] / 1.5)
        self.assertGreater(player_training.agrees(player, self.found), 0.6)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "player.pt"
            player.save(path)
            again = Player.load(path, self.engine)
            with self.assertRaisesRegex(ValueError, "another kind of network"):
                Judge.load(path, self.engine)
        pairs = zip(player.decide(self.found), again.decide(self.found), strict=True)
        self.assertTrue(all(np.allclose(one, other) for one, other in pairs))

    def test_choices_and_places_are_learned_apart(self):
        def weights(decisions):
            player = Player.new(self.engine, Size(16, 1, 2))
            for layer in (player.network.score, player.network.places):
                torch.nn.init.normal_(layer.weight)
            losses = player.study(decisions, torch.optim.SGD(player.network.parameters()))
            grads = player.network.score.weight.grad, player.network.places.weight.grad
            return losses, [None if g is None else g.clone() for g in grads]

        some = self.found.take(np.arange(20))
        silent = replace(some, chances=np.zeros_like(some.chances))
        both, (score, places) = weights(some)
        ends, (none, alone) = weights(silent)
        self.assertFalse(none.any())
        self.assertTrue(np.isnan(ends["choices"]))
        self.assertAlmostEqual(ends["places"], both["places"], 5)
        self.assertGreater(torch.cosine_similarity(alone, places, 1).min(), 0.999)
        choices, (alone, none) = weights(some.ending(False))
        self.assertFalse(none.any())
        self.assertTrue(np.isnan(choices["places"]))
        self.assertAlmostEqual(choices["choices"], both["choices"], 5)
        self.assertGreater(torch.cosine_similarity(alone, score, 1).min(), 0.999)
        # Company that says nothing about one of them does not make it count less.
        mixed, _ = weights(Decisions.joined([silent, some.ending(False)]))
        self.assertAlmostEqual(mixed["places"], both["places"], 5)
        self.assertAlmostEqual(mixed["choices"], both["choices"], 5)

    def test_some_games_are_never_learned_from(self):
        def teaching(stage, kind, number):
            games = player_training.Players(stage, CARDS, None, 1, ["cpu"], 0)
            self.addCleanup(games.__exit__)
            return games._to_learn(self.found, kind, number), games.held

        for stage, kind in (("improve", "quick"), ("improve", "loose")):
            learned, held = teaching(stage, kind, 1)
            self.assertFalse(held or learned.chances.any())
            self.assertTrue(learned.positions.places.all())
            learned, held = teaching(stage, kind, 0)
            self.assertIsNone(learned)
            self.assertEqual(len(held[0]), len(self.found))
        for stage, kind in (("improve", "searched"), ("repair", "quick")):
            learned, held = teaching(stage, kind, 8)
            self.assertFalse(learned.positions.places.any())
            self.assertTrue(np.array_equal(learned.chances, self.found.chances))
            self.assertEqual(len(held[0]), len(self.found))
            learned, held = teaching(stage, kind, 9)
            self.assertIs(learned, self.found)
            self.assertFalse(held)
        learned, held = teaching("copy", "copied", 0)
        self.assertIs(learned, self.found)

    def test_which_games_are_played(self):
        def kinds(stage):
            games = player_training.Players(stage, CARDS, None, 1, ["cpu"], 0)
            self.addCleanup(games.__exit__)
            found = []
            for games.sent in range(10):
                found.append(games._kind())
            return Counter(found)

        self.assertEqual(kinds("copy"), {"copied": 10})
        self.assertEqual(kinds("improve"), {"searched": 2, "quick": 4, "loose": 4})
        self.assertEqual(kinds("repair"), {"quick": 5, "loose": 5})

    def test_a_share_of_the_games_has_themes(self):
        games = player_training.Players("improve", CARDS, None, 1, ["cpu"], 0)
        self.addCleanup(games.__exit__)
        for share in (0.0, 0.3, 1.0):
            games.themes = share
            found = Counter()
            for games.sent in range(100):
                found[games._kind()] += games._with_themes()
            wanted = {"searched": 20, "quick": 40, "loose": 40}
            self.assertEqual(found, Counter({k: round(share * n) for k, n in wanted.items()}))

    def test_what_is_told_about_themes(self):
        scam = Gift("scam")
        sides = ["player"] * 8
        matches = [
            Match(1, sides, tuple(range(8)), given={0: scam, 3: Gift("dwarves")}),
            Match(2, sides, tuple(range(8)), given={1: scam, 5: Gift("scam", whole=True)}),
            Match(3, sides, given={1: scam}),  # not finished
            Match(
                4, sides, tuple(range(8)), committed={6: 9},
                builds={6: Build("treants"), 7: Build("scam")},
            ),
        ]  # fmt: skip
        told = player_training._given(matches)
        self.assertEqual(told, {
            "places with themes": "dwarves 4.0 scam 1.5 (3)",
            "places with whole boards": "scam 6.0 (1)",
            "places going for a build": "treants 7.0 (1)",
        })  # fmt: skip
        self.assertEqual(player_training._given([]), {})

    def test_the_champion_takes_the_seats_of_the_trained_one(self):
        for cast in (player_training.CAST, player_training.QUICK_CAST):
            self.assertEqual(player_training.against(cast, False), cast)
            other = player_training.against(cast, True)
            self.assertEqual(other[-3:], ("player", "champion", "champion"))
            self.assertEqual((len(other), "trained" in other), (8, False))

    def test_what_is_told_about_a_specialist(self):
        sides = ["player", "searcher"] + ["champion"] * 6
        matches = [
            Match(1, sides, tuple(range(8)), built={0: (5, 7, 1), 1: (5, 7, 0), 2: (0, 7, 0)}),
            Match(2, sides, tuple(range(8)), built={0: (4, 7, 1), 1: (1, 7, 1)}),
            Match(3, sides, built={0: (5, 7, 1)}),  # not finished
        ]
        self.assertEqual(player_training._specialised(matches, "dwarves"), {
            "its dwarves": "0.500 place 1.00 others 2.00 cards 3.75",
            "champion's dwarves": "0.000 others 3.00 cards 0.00",
        })  # fmt: skip
        self.assertEqual(player_training._specialised([], "dwarves"), {})

    def test_how_far_one_side_is_ahead(self):
        sides = ["searcher"] * 4 + ["trained"] * 4
        matches = [Match(n, sides, tuple(range(8))) for n in range(3)] + [Match(9, sides)]
        self.assertEqual(player_training.ahead(matches, "searcher", "trained"), (4, 0))
        self.assertIsNone(player_training.ahead(matches[:1], "searcher", "trained"))
        self.assertIsNone(player_training.ahead(matches, "searcher", "player"))

    def test_both_stages_and_going_on(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "player.pt"

            def train(stage, seconds, **search):
                return list(player_training.train(
                    stage, CARDS, path, seconds / 3600, 2, size=Size(16, 1, 2),
                    batch=64, pool=128, check_games=2, report=1, **search,
                ))  # fmt: skip

            def kept():
                return Player.load(path, self.engine)

            with self.assertRaisesRegex(ValueError, "let it copy first"):
                train("improve", 1)
            _, *copied = train("copy", 2)
            self.assertIn("agrees", copied[-1])
            seconds = Player.load(path, self.engine).about["seconds"]
            train("copy", seconds + 1)
            about = Player.load(path, self.engine).about
            self.assertGreater(about["steps"], copied[-1]["steps"])
            with mock.patch.object(player_training, "GAMES", 1):
                improved = train("improve", 1, tries=2)
                before = kept()
                # It goes on with another search, and forgets nothing.
                more = train("improve", before.about["seconds"] + 1, tries=3, beta=9.0)
            self.assertIn("changed by search", improved[0])
            self.assertEqual(before.about["stage"], "improve")
            self.assertEqual(before.about["steps"], improved[-1]["steps"])
            self.assertGreater(more[0]["steps"], before.about["steps"])
            self.assertGreater(more[0]["games"], before.about["games"])
            self.assertGreater(kept().about["seconds"], before.about["seconds"] + 1)
            taken = [p.steps["state"][0]["step"].item() for p in (before, kept())]
            self.assertEqual(taken, [improved[-1]["steps"], more[-1]["steps"]])
            for line in (improved[-1], more[-1]):
                self.assertIn("surprise, new games", line)
            with self.assertRaisesRegex(ValueError, "only improving"):
                train("repair", 1, themes=0.3)
            with self.assertRaisesRegex(ValueError, "from 0 to 1"):
                train("improve", 1, themes=30)
            with mock.patch.object(player_training, "GAMES", 2):
                seconds = kept().about["seconds"] + 4
                with_themes = train("improve", seconds, tries=2, themes=1.0)
            self.assertTrue(any("places with themes" in line for line in with_themes))
            self.assertFalse(any("player ahead of trained" in line for line in with_themes))
            with self.assertRaisesRegex(ValueError, "at least one world"):
                train("improve", 1, tries=0)
            champion = Path(folder) / "champion.pt"
            with self.assertRaisesRegex(ValueError, "there is no"):
                train("improve", 1, champion=champion)
            champion.write_bytes(path.read_bytes())
            before_it = champion.read_bytes()
            with self.assertRaisesRegex(ValueError, "another file"):
                train("improve", 1, champion=path)
            with self.assertRaisesRegex(ValueError, "no games of its own"):
                train("copy", 1, champion=champion)
            with mock.patch.object(player_training, "GAMES", 2):
                seconds = kept().about["seconds"] + 3
                *_, beaten = train("improve", seconds, tries=2, champion=champion)
            self.assertIn("player ahead of champion", beaten)
            self.assertNotIn("player ahead of trained", beaten)
            self.assertEqual(champion.read_bytes(), before_it)
            for wrong, why in (
                ({"build": "dwarves"}, "needs a champion"),
                ({"build": "elves", "champion": champion}, "no such build"),
                ({"build": "dwarves", "champion": champion, "bonus": 9}, "from 0 to 7"),
            ):
                with self.assertRaisesRegex(ValueError, why):
                    train("improve", 1, **wrong)
            # A specialist counts its hours from its own start, and goes on after a stop.
            learned, special = kept().about, {"build": "dwarves", "champion": champion}
            with mock.patch.object(player_training, "GAMES", 2):
                *_, last = train("improve", 3, tries=2, **special)
                self.assertEqual(last["bonus"], 0)
                self.assertIn("champion's dwarves", last)
                mine = kept().about
                self.assertEqual(mine["build"], "dwarves")
                self.assertLess(mine["seconds"], learned["seconds"])
                self.assertGreaterEqual(mine["earlier"], learned["games"])
                train("improve", mine["seconds"] + 2, tries=2, **special)
            self.assertGreater(kept().about["steps"], mine["steps"])
            self.assertEqual(kept().about["earlier"], mine["earlier"])
            with mock.patch.object(player_training, "GAMES", 1):
                played, repaired = kept().about, train("repair", 4)
            self.assertIn("agrees", repaired[-1])
            self.assertNotIn("changed by search", repaired[-1])
            # Later games of the other stage are new ones.
            self.assertGreaterEqual(kept().about["earlier"], played["games"])
            with self.assertRaisesRegex(ValueError, "past copying"):
                train("copy", 1)


if __name__ == "__main__":
    unittest.main()
