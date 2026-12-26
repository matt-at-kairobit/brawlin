import unittest
from itertools import count

from brawlin.positions import arrange
from brawlin.protocol import Zone
from tests.test_evaluate import params
from tests.test_state import card

CARDS = [
    params(1, "Pig", 2, 3, 3),
    params(2, "Lightning Dragon", 4, 10, 1, keywords=["Flying", "Ambush"]),
    params(3, "Cupid", 5, 1, 10, keywords=["Flying", "Ranged"]),
    params(4, "Court Wizard", 4, 4, 2, keywords=["Ranged"]),
    params(5, "Vain-Pire", 3, 4, 4, "Slay: +1/+1 permanently.", keywords=["Slay"]),
    params(6, "Mim", 2, 0, 3, "Support: +3 Attack", keywords=["Support"]),
    params(7, "Fanny", 4, 4, 4, "Dwarf Support: +4/+4", keywords=["Support"]),
    params(8, "Dwarf", 2, 3, 3, tribes=["Dwarf"]),
    params(9, "Baba Yaga", 5, 3, 6, "Ranged Support: +3 Attack and double Slay "
           "abilities.", keywords=["Ranged", "Support"]),
    params(10, "Darkwood Creeper", 3, 0, 3),
    params(11, "Riverwish Mermaid", 4, 4, 8, "Support: Give characters in front of me "
           '"Slay: +1/+1 permanently."', keywords=["Support"]),
]  # fmt: skip
CATALOG = {p.uuid: p for p in CARDS}


def places(*cards):
    """The board from slot 0 to 6 once arranged. A card is a template and its attack,
    or only a template."""
    numbers, table = count(), []
    for item in cards:
        template, attack = item if isinstance(item, tuple) else (item, None)
        slot = next(numbers)
        attack = CATALOG[template].attack if attack is None else attack
        table.append(card(f"{slot}", Zone.CHARACTER, slot, template=template, attack=attack))
    slots = arrange(table, CATALOG)
    assert len(set(slots.values())) == len(table)  # nobody shares a place
    found = {slots[c.id]: (c.template, c.attack) for c in table}
    return [found.get(slot, (None, 0))[0] for slot in range(7)], found


class PositionsTest(unittest.TestCase):
    def check(self, cards, expected):
        self.assertEqual(places(*cards)[0], expected)

    def test_who_attacks_the_back_row_goes_first(self):
        # Then Ranged ones without room behind, then Slay, then the rest.
        self.check([1, 5, 4, 2, (4, 9), (4, 9), (4, 9)], [2, 4, 5, 1, 4, 4, 4])

    def test_cupid_is_ranged_but_belongs_in_front(self):
        self.check([1, 1, 1, 3], [3, 1, 1, 1, None, None, None])

    def test_the_strongest_first_among_equals(self):
        _, found = places((1, 3), (1, 9), (1, 5), (1, 7))
        self.assertEqual([found[n][1] for n in range(4)], [9, 7, 5, 3])

    def test_the_strongest_ranged_ones_stay_behind(self):
        _, found = places((4, 1), (4, 2), (4, 3), (4, 4), 1, 1, 1)
        self.assertEqual(found[0], (4, 1))
        self.assertEqual([found[n][1] for n in (4, 5, 6)], [4, 3, 2])

    def test_slay_starts_the_back_row_when_there_is_room(self):
        self.check([2, 5, 1, 1], [2, 1, 1, None, 5, None, None])
        self.check([1, 1, 1, 2, 5, 4, 4], [2, 1, 1, 1, 5, 4, 4])

    def test_slay_that_would_attack_first_stays(self):
        self.check([1, 5, 1], [5, 1, 1, None, None, None, None])

    def test_slay_does_not_push_out_support(self):
        self.check([2, 5, 1, 1, 6, 6, 6], [2, 5, 1, 1, 6, 6, 6])

    def test_support_goes_behind_whom_it_helps(self):
        found, _ = places(7, 1, 8, 1, 1)
        dwarf, fanny = found.index(8), found.index(7)
        self.assertIn(dwarf, {4: (0, 1), 5: (1, 2), 6: (2, 3)}[fanny])
        self.assertIn(places(11, 1, 1)[0].index(11), (4, 5, 6))

    def test_support_for_nobody_does_not_need_the_back_row(self):
        self.check([7, 4, 4, 4, 1], [7, 1, None, None, 4, 4, 4])

    def test_baba_yaga_doubles_slay(self):
        found, _ = places(5, (1, 9), (1, 9), (1, 9), 9, 4, 4)
        self.assertEqual(found[0], 5)
        self.assertEqual(found[4], 9)

    def test_attack_from_a_support_does_not_count(self):
        # The first has 5 only because Mim is behind it.
        _, found = places((1, 5), (1, 1), (1, 1), (1, 4), 6)
        self.assertEqual(found[0], (1, 4))

    def test_what_works_only_alive_hides(self):
        self.assertIn(places(10, 1, 1, 1)[0].index(10), (4, 5, 6))

    def test_equals_stay_where_they_are(self):
        table = [
            card(f"{slot}", Zone.CHARACTER, slot, template=template, attack=4)
            for slot, template in enumerate([4, 4, 1, 1, 4, 4, 4])
        ]
        slots = arrange(table, CATALOG)
        self.assertEqual(slots, {c.id: c.slot for c in table})

    def test_someone_stands_in_front(self):
        self.assertIsNotNone(places(4, 4)[0][0])
        self.assertIsNotNone(places(6)[0][0])
        self.assertEqual(arrange([], CATALOG), {})


if __name__ == "__main__":
    unittest.main()
