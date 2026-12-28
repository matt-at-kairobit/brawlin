"""Play several games unattended, one after another.

Kept slow on purpose, for the operator's terms: never two games at once, a pause
between them, a limit on each run, and no insisting when something is wrong.
"""

import hashlib
import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from time import sleep

from .bot import Stuck
from .client import Refused

log = logging.getLogger(__name__)

PAUSE = 60.0  # seconds between games
MOST_GAMES = 30  # in one run, about five hours
MOST_FAILURES = 2  # in a row

# Everything that decides a move. Changing any of it makes a new version.
DECIDING = (
    "bot.py", "evaluate.py", "habits.json", "moves.py", "policy.py", "positions.py",
    "state.py",
)  # fmt: skip


def version(files: Iterable[str] = (), folder: Path = Path(__file__).parent) -> str:
    """A short fingerprint of the code and weights that choose the moves.

    files are the ones that matter to one strategy only.
    """
    return fingerprint((*DECIDING, *files), folder)


def fingerprint(files: Iterable[str], folder: Path = Path(__file__).parent) -> str:
    digest = hashlib.sha256()
    for name in files:
        if name.endswith((".npz", ".pt")):
            text = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        else:
            text = (folder / name).read_text("utf-8")  # the same for any line endings
        digest.update(f"{Path(name).name}\0{text}\0".encode())
    return digest.hexdigest()[:8]


def run(
    play: Callable[[], int],
    games: int,
    pause: float = PAUSE,
    wait: Callable[[float], None] = sleep,
) -> int:
    """Call play that many times and return how many games were finished.

    A lost connection or a stuck game costs one game; two in a row end the run.
    Anything else ends it at once: a failed login, a server that turns us away,
    another person in the game, or a bug.
    """
    if not 1 <= games <= MOST_GAMES:
        raise ValueError(f"between 1 and {MOST_GAMES} games")
    finished = failures = 0
    for number in range(1, games + 1):
        if number > 1:
            wait(pause)
        try:
            placement = play()
        except Refused:
            raise
        except (Stuck, OSError) as error:
            failures += 1
            if number == games or failures == MOST_FAILURES:
                raise
            log.warning("game %d of %d failed: %s", number, games, error)
        else:
            finished, failures = finished + 1, 0
            log.info("game %d of %d: place %d", number, games, placement)
    return finished
