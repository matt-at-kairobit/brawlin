"""Log in to the community server and ask it for a Practice game.

Practice is the only kind of game the bot asks for; a private game is one that a
person asked for, and group.py joins it. Only the operator's own game server is
accepted in the answer. Accounts are never created. See docs/login.md.

remember() signs in once with an email and password and links a random token to
the account, like the game's "remember me". From then on log_in() needs only the
token. The password is never stored.
"""

import json
import secrets
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path

URL = "https://sbb-cs.mgn.pub:8443"
GAME_SERVER = "149.28.14.38"
TITLE_ID = "10282"
BUILD_ALIAS = "1695780d-fc5d-4f1e-8589-09f7097bb933"  # environment "Atlantis"
PRACTICE = "PvE"  # what the client's Practice button sends, with no settings


class LoginError(RuntimeError):
    pass


@dataclass(frozen=True)
class Account:
    session_ticket: str = field(repr=False)
    entity_token: str = field(repr=False)
    entity_id: str


def remember(email: str, password: str, path: str | Path, url: str = URL) -> None:
    """Sign in and save a login token for the account, never replacing one."""
    if Path(path).exists():
        raise LoginError(f"{path} already holds a login")
    body = {"TitleId": TITLE_ID, "Email": email, "Password": password}
    account = _account(post(url, "/Client/LoginWithEmailAddress", body))
    token = secrets.token_hex(32).upper()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(token + "\n", encoding="ascii")
    try:
        headers = {"X-Authorization": account.session_ticket}
        post(url, "/Client/LinkCustomID", {"CustomId": token}, headers)
    except LoginError:
        Path(path).unlink()
        raise


def log_in(path: str | Path, url: str = URL) -> Account:
    """Log in with the token saved by remember()."""
    try:
        token = Path(path).read_text(encoding="ascii").strip()
    except FileNotFoundError:
        raise LoginError(f"no login in {path}; run the login command first") from None
    body = {"TitleId": TITLE_ID, "CustomId": token, "CreateAccount": False}
    return _account(post(url, "/Client/LoginWithCustomID", body))


def _account(data: dict) -> Account:
    try:
        entity = data["EntityToken"]
        return Account(
            data["SessionTicket"], entity["EntityToken"], entity["Entity"]["Id"]
        )
    except (KeyError, TypeError):
        raise LoginError("the login answer has an unexpected form") from None


def request_practice(
    account: Account, url: str = URL, game_server: str = GAME_SERVER
) -> tuple[str, int]:
    """The address and port of a Practice game."""
    body = {
        "BuildAliasParams": {"AliasId": BUILD_ALIAS},
        "SessionId": str(uuid.uuid4()),
        "SessionCookie": PRACTICE,
        "InitialPlayers": [f"title_player_account!{account.entity_id}"],
        "PreferredRegions": ["WestUs"],
    }
    path = "/MultiplayerServer/RequestMultiplayerServer"
    data = post(url, path, body, {"X-EntityToken": account.entity_token})
    try:
        host, port = data["IPV4Address"], int(data["Ports"][0]["Num"])
    except (KeyError, IndexError, TypeError, ValueError):
        raise LoginError("the server answer has an unexpected form") from None
    if host != game_server:
        raise LoginError(f"sent to {host}, which the permission does not cover")
    return host, port


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_):
        return None  # a redirect would take the credentials somewhere else


def post(url: str, path: str, body: dict, headers: dict | None = None) -> dict:
    """One request, never retried. Errors name the problem, not the credentials."""
    request = urllib.request.Request(
        url + path,
        json.dumps(body).encode(),
        {"Content-Type": "application/json"} | (headers or {}),
    )
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=15) as reply:
            answer = json.load(reply)
    except urllib.error.HTTPError as error:
        with error:
            raise LoginError(f"{path}: HTTP {error.code}{_reason(error)}") from None
    except (OSError, ValueError) as error:
        raise LoginError(f"{path}: {error}") from None
    data = answer.get("data") if isinstance(answer, dict) else None
    if not isinstance(data, dict):
        raise LoginError(f"{path}: the answer holds no data")
    return data


def _reason(error: urllib.error.HTTPError) -> str:
    try:
        answer = json.load(error)
        return f" {answer.get('error', '')}: {answer.get('errorMessage', '')}"
    except (ValueError, AttributeError, OSError):
        return ""
