"""Join a private game that a person hosts.

The game calls a private lobby a group, and its code is the group's name. This
does what the game does for a guest: join, look at the group every few seconds,
and go where the host's game is. It cannot make a group or start a game. See
"Private games" in docs/login.md.
"""

import contextlib
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from time import monotonic, sleep

from .login import GAME_SERVER, URL, Account, LoginError, post

log = logging.getLogger(__name__)

EVERY = 5.0  # seconds between looks, as in the game
PATIENCE = 600.0  # how long to wait for the host
MOST_FAILURES = 3  # looks in a row that may go wrong
PLAYING = "members"  # the role of someone who is in the game, not in the lobby


@dataclass(frozen=True)
class Group:
    id: str
    account: Account
    url: str

    @property
    def entity(self) -> dict:
        return {"Id": self.id, "Type": "group"}

    @property
    def me(self) -> dict:
        return {"Id": self.account.entity_id, "Type": "title_player_account"}

    def ask(self, path: str, body: dict) -> dict:
        return _ask(self.account, self.url, path, body)


@contextlib.contextmanager
def joined(
    account: Account, name: str, player: str, url: str = URL
) -> Iterator[Group]:
    """Be in the group with this name, and leave it at the end whatever happens."""
    group = join(account, name, player, url)
    try:
        yield group
    finally:
        try:
            _call(account, url, "LeaveGroup", {"groupId": group.id})
        except LoginError as error:  # must not hide how the game went
            log.warning("could not leave the group: %s", error)


def join(account: Account, name: str, player: str, url: str = URL) -> Group:
    """Join the group with this name, shown to the others as player."""
    values = {"displayName": player, "groupName": name.strip()}
    data = _call(account, url, "JoinGroup", values)
    if data.get("Error"):
        raise LoginError("could not join the group: is the name right?")
    found = _group_id(data.get("FunctionResult"))
    if found is None:
        raise LoginError(
            "could not join the group: the answer names no group, only "
            f"{_names(data.get('FunctionResult')) or 'nothing'}"
        )
    return Group(found, account, url)


def wait(
    group: Group,
    game_server: str = GAME_SERVER,
    every: float = EVERY,
    patience: float = PATIENCE,
    pause: Callable[[float], None] = sleep,
) -> tuple[str, int]:
    """The address and port of the game, once the host has started it.

    A group keeps the address of its last game, so only a change counts, as in the
    game. The server gives every game the same address: a group is good for one game.
    """
    until = monotonic() + patience
    before, failures = None, 0
    while True:
        try:
            now = _address(group)
            if before is not None and now != before and all(now):
                break
            if before is None:
                before = now
                if all(now):
                    log.warning(
                        "this group already had a game, so we would not notice another: "
                        "ask the host for a new group"
                    )
            _be_ready(group)
            failures = 0
        except LoginError as error:
            failures += 1
            if failures == MOST_FAILURES:
                raise
            log.warning("could not look at the group: %s", error)
        if monotonic() >= until:
            raise LoginError("the host did not start a game in time")
        pause(every)
    host, port = now
    if host != game_server:
        raise LoginError(f"sent to {host}, which the permission does not cover")
    try:
        group.ask("/Group/AddMembers", _role(group))
    except LoginError as error:  # only what the others see in the lobby
        log.warning("could not tell the group that we are playing: %s", error)
    return host, port


def _address(group: Group) -> tuple[str, int]:
    """Where the group's game is; empty and 0 if there has not been one."""
    asked = {"Entity": group.entity, "EscapeObject": True}
    objects = group.ask("/Object/GetObjects", asked).get("Objects") or {}
    try:
        port = _value(objects, "serverPort")
        return _value(objects, "serverIp"), int(port or 0)
    except (AttributeError, TypeError, ValueError):
        raise LoginError("the group's data has an unexpected form") from None


def _value(objects: dict, name: str) -> str:
    held = objects.get(name) or {}
    value = held.get("EscapedDataObject")
    if value is None:
        value = held.get("DataObject")
    return "" if value is None else str(value).strip().strip('"')


def _be_ready(group: Group) -> None:
    """The host starts with the players who are not marked as playing."""
    roles = group.ask("/Group/ListGroupMembers", {"Group": group.entity})
    try:
        playing = {
            member["Key"]["Id"]
            for role in roles.get("Members") or ()
            if role["RoleId"] == PLAYING
            for member in role.get("Members") or ()
        }
    except (AttributeError, KeyError, TypeError):
        raise LoginError("the list of members has an unexpected form") from None
    if group.account.entity_id in playing:
        group.ask("/Group/RemoveMembers", _role(group))


def _role(group: Group) -> dict:
    return {"Group": group.entity, "Members": [group.me], "RoleId": PLAYING}


def _call(account: Account, url: str, function: str, values: dict) -> dict:
    body = {"FunctionName": function, "FunctionParameter": values}
    return _ask(account, url, "/CloudScript/ExecuteFunction", body)


def _ask(account: Account, url: str, path: str, body: dict) -> dict:
    return post(url, path, body, {"X-EntityToken": account.entity_token})


def _names(answer: object) -> str:
    """What an answer holds, without the values: enough to see how to read it."""
    if not isinstance(answer, dict):
        return ""
    held = ((key, _names(value)) for key, value in answer.items())
    return ", ".join(f"{key} ({inside})" if inside else key for key, inside in held)


def _group_id(answer: object) -> str | None:
    """The id in {"Group": {"Id": ...}}, however deep.

    We know what the game reads from the answer, but not what it is wrapped in.
    """
    if not isinstance(answer, dict):
        return None
    for key, value in answer.items():
        if key.lower() == "group" and isinstance(value, dict):
            found = value.get("Id") or value.get("id")
            if isinstance(found, str):
                return found
    return next(filter(None, map(_group_id, answer.values())), None)
