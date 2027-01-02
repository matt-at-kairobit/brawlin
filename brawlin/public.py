"""Join a public game: wait in the same queue as people who press Play.

    with waiting(account) as ticket:
        host, port = wait(ticket)

This does what the game does: ask for a ticket, look every ten seconds whether there is a
match, ask where it is played, and drop the ticket. A ticket is never left behind, as a
match with nobody in our seat would spoil the game for the others. See "Public games"
in docs/login.md.
"""

import contextlib
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from time import monotonic, sleep

from .login import GAME_SERVER, URL, Account, LoginError, post

log = logging.getLogger(__name__)

NAME = "8P_RANKED_Atlantis"
EVERY = 10.0  # seconds between looks, as in the game
GIVE_UP = 60  # seconds that a ticket is good for, as in the game
PATIENCE = 600.0  # how long to wait for a match, with one ticket after another
MOST_FAILURES = 3  # looks in a row that may go wrong
TOP_ELO, BEGINNER = 1800, 300  # the game counts no more, and that much less for a beginner
SQUIRE = 500  # rank points of who is no beginner any more


@dataclass
class Ticket:
    account: Account
    url: str
    rank: int
    id: str | None = field(default=None, init=False)

    @property
    def entity(self) -> dict:
        return {"Id": self.account.entity_id, "Type": "title_player_account"}

    def ask(self, what: str, **body) -> dict:
        headers = {"X-EntityToken": self.account.entity_token}
        return post(self.url, f"/Match/{what}", {"QueueName": NAME, **body}, headers)

    def enter(self) -> None:
        about = {
            "latencies": [{"region": "WestUs", "latency": 100}],
            "playerCount": 1, "rank": self.rank,
        }  # fmt: skip
        creator = {"Attributes": {"DataObject": about}, "Entity": self.entity}
        made = self.ask(
            "CreateMatchmakingTicket", Creator=creator, GiveUpAfterSeconds=GIVE_UP
        )
        if not isinstance(made.get("TicketId"), str):
            raise LoginError("the queue gave no ticket")
        self.id = made["TicketId"]

    def leave(self) -> None:
        self.ask("CancelAllMatchmakingTicketsForPlayer", Entity=self.entity)


@contextlib.contextmanager
def waiting(account: Account, url: str = URL) -> Iterator[Ticket]:
    """Be in the queue, and leave it at the end whatever happens."""
    ticket = Ticket(account, url, rank(account, url))
    try:
        ticket.enter()
        yield ticket
    finally:
        try:
            ticket.leave()
        except LoginError as error:  # must not hide what went wrong before
            log.warning("could not leave the queue: %s", error)


def wait(
    ticket: Ticket,
    game_server: str = GAME_SERVER,
    every: float = EVERY,
    patience: float = PATIENCE,
    pause: Callable[[float], None] = sleep,
) -> tuple[str, int]:
    """The address and port of the game, once there are enough players."""
    until, failures = monotonic() + patience, 0
    while True:
        pause(every)
        try:
            now = ticket.ask("GetMatchmakingTicket", TicketId=ticket.id, EscapeObject=False)
            failures = 0
        except LoginError as error:
            failures += 1
            if failures == MOST_FAILURES:
                raise
            log.warning("could not look at the queue: %s", error)
            now = {}
        if now.get("Status") == "Matched":
            return _place(ticket, now.get("MatchId"), game_server)
        if monotonic() >= until:
            raise LoginError("not enough players for a game in time")
        if now.get("Status") == "Canceled":
            reason = now.get("CancellationReasonString")
            if str(reason).lower() != "timeout":
                raise LoginError(f"the queue turned us away: {reason}")
            log.info("no match yet, in the queue again")
            ticket.enter()


def _place(ticket: Ticket, match: object, game_server: str) -> tuple[str, int]:
    found = ticket.ask(
        "GetMatch", MatchId=match, EscapeObject=False, ReturnMemberAttributes=False
    )
    try:
        server = found["ServerDetails"]
        host, port = server["IPV4Address"], int(server["Ports"][0]["Num"])
    except (KeyError, IndexError, TypeError, ValueError):
        raise LoginError("the match has an unexpected form") from None
    if host != game_server:
        raise LoginError(f"sent to {host}, which the permission does not cover")
    return host, port


def rank(account: Account, url: str = URL) -> int:
    """How strong the queue is told we are: what the game makes of our statistics."""
    headers = {"X-Authorization": account.session_ticket}
    found = post(url, "/Client/GetPlayerStatistics", {}, headers).get("Statistics")
    try:
        held = {one["StatisticName"]: int(one["Value"]) for one in found or ()}
    except (KeyError, TypeError, ValueError):
        raise LoginError("the statistics have an unexpected form") from None
    elo = min(held.get("ELO", 0), TOP_ELO)
    if not held.get("Crowns") and held.get("Rank", 0) < SQUIRE:
        elo -= BEGINNER
    return max(elo, 0)
