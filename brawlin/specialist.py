"""A copy of the player that learns to play one build well.

The player does not go for a build that it plays badly, and does not learn to play it
because it never goes for it. A specialist gets out of that: at first its games count as if
they had ended some places better when its last board was one of the build. In
some games it is also pushed, gently, to take the cards of the build, and learns to choose
like that as far as its search agrees. Both then fade to nothing, and the rest of the training is only about where it ends. Whoever still
plays the build after that has found that it is good, and whoever does not, that it is not.

self_play.py asks this for the learning seats of `Match.special`, and player_training.py
says how large the bonus is. See docs/player.md.
"""

import random
from collections.abc import Sequence
from dataclasses import dataclass

from .builds import ENOUGH

BONUS = 2.0  # places, for a whole board of the build
FULL_UNTIL = 0.4  # of the training, and then it fades
GONE_FROM = 0.7  # so that the rest is about nothing but the place
PULL = 3.0  # as in builds.py, but gentler: the player still says no to a bad card
PUSHED_FROM = 4  # the round


@dataclass(frozen=True)
class Special:
    name: str  # of the build
    bonus: float = 0.0  # places
    pull: float = 0.0  # for those who are pushed

    def place(self, place: int, made: tuple[int, int, int], rng: random.Random) -> int:
        """What this place counts as, with a last board of which `builds.count` says this.
        A part of a place is left to chance, so that it is right on average."""
        gained = self.bonus * share(made)
        whole = int(gained)
        return max(1, place - whole - (rng.random() < gained - whole))


def share(made: tuple[int, int, int]) -> float:
    """How much of the build is there, from 0 to 1. Every card counts, from the first
    one, and one that it is about counts twice. So all of it is one of those and three
    others: then it is `there`."""
    ours, _, about = made
    return min(1.0, (ours + (about > 0)) / (ENOUGH + 1))


def there(made: tuple[int, int, int]) -> bool:
    """Whether to call it a board of the build."""
    return made[0] >= ENOUGH and made[2] > 0


def fading(bonus: float, gone: float) -> float:
    """What is left of the bonus when this share of the training is over."""
    return bonus * min(1.0, max(0.0, (GONE_FROM - gone) / (GONE_FROM - FULL_UNTIL)))


def counted(
    special: Special, seed: int, places: Sequence[int], built: dict[int, tuple]
) -> dict[int, int]:
    """For each place in a game, what it counts as."""
    return {
        int(place): special.place(
            int(place), built.get(seat, (0, 0, 0)), random.Random(f"{seed} {seat} bonus")
        )
        for seat, place in enumerate(places)
    }
