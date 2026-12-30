import random
import unittest
from statistics import mean

from brawlin.specialist import Special, counted, fading, share, there


class SpecialTest(unittest.TestCase):
    def test_how_much_of_a_build_is_there(self):
        # Of the build, on the board, and what it is about.
        for made, wanted in (
            ((0, 7, 0), 0), ((1, 7, 0), 0.2), ((1, 7, 1), 0.4), ((2, 7, 1), 0.6),
            ((4, 7, 0), 0.8), ((4, 7, 1), 1), ((7, 7, 2), 1),
        ):  # fmt: skip
            self.assertEqual(share(made), wanted, made)
        self.assertTrue(there((4, 7, 1)))
        self.assertFalse(there((6, 7, 0)) or there((3, 7, 1)))

    def test_a_board_of_the_build_counts_for_more(self):
        special, rng = Special("dwarves", 2.0), random.Random(1)
        whole, none, part = (6, 7, 1), (0, 7, 0), (1, 7, 0)
        self.assertEqual([special.place(n, whole, rng) for n in (1, 2, 3, 8)], [1, 1, 1, 6])
        self.assertEqual([special.place(n, none, rng) for n in range(1, 9)], [*range(1, 9)])
        self.assertAlmostEqual(
            mean(special.place(6, part, rng) for _ in range(4000)), 5.6, delta=0.05
        )
        self.assertEqual(Special("dwarves").place(5, whole, rng), 5)

    def test_every_place_of_a_game(self):
        found = counted(Special("dwarves", 1.0), 7, (3, 1, 2), {0: (6, 6, 1), 2: (0, 5, 0)})
        self.assertEqual(found, {3: 2, 1: 1, 2: 2})

    def test_the_bonus_fades_and_is_gone_for_the_last_part(self):
        for gone, wanted in ((0, 2), (0.4, 2), (0.55, 1), (0.7, 0), (1, 0), (1.2, 0)):
            self.assertAlmostEqual(fading(2.0, gone), wanted)


if __name__ == "__main__":
    unittest.main()
