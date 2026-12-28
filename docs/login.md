# How the client logs in

Traced on 2026-12-24 from the installed client only (IL2CPP metadata,
`GameAssembly.dll`, the asset files) and the game's own `Player.log`. The bot then
logged in this way and played a full Practice game on the live server the same day.
Items marked *(accepted)* were guesses the server accepted, so they work but may not
all be required.

## Short answer

The token in the UDP connection request is the **PlayFab session ticket**: the
`SessionTicket` field of the login response, sent as ASCII. The fan server
imitates PlayFab's client API, so a headless client makes one HTTPS login and one
HTTPS server request before it opens the UDP connection.

## Sequence

| Step | Call | Notes |
|---|---|---|
| 1 | `POST /Client/LoginWithSteam` or `/Client/LoginWithCustomID` | returns `SessionTicket`, `EntityToken`, `PlayFabId` |
| 2 | `POST /MultiplayerServer/RequestMultiplayerServer` | returns the game server's address and port |
| 3 | UDP connect, then connection request | token = `SessionTicket` |

The base URL is `https://sbb-cs.mgn.pub:8443`, set in `PlayFabSharedSettings` with
title id `10282`. Bodies are JSON as in the stock PlayFab SDK *(accepted)*.

### 1. Login

"I'm new" (`LoginController.OnImNewPressed`) picks one of two requests, both with
`CreateAccount` true:

- **Steam ticket present:** `LoginWithSteam`. `SteamTicket` is the output of
  `SteamUser.GetAuthSessionTicket` as lowercase hex.
- **No Steam ticket:** `LoginWithCustomID`. `CustomId` is
  `customId-<new guid>-<new guid>`, which makes a fresh account.

With "remember me" on, the client links a random custom id to the account and
later signs in with `LoginWithCustomID` using it (`SignInWithStoredCredentials`).
There is also an email and password form.

### 2. Server request

`PlayFabManager.requestServer` fills in:

| Field | Value |
|---|---|
| `BuildAliasParams.AliasId` | `1695780d-fc5d-4f1e-8589-09f7097bb933`, for environment `Atlantis` |
| `SessionId` | new guid |
| `SessionCookie` | game mode, then any settings, as `Mode\|Setting:value` |
| `InitialPlayers` | `title_player_account!<entity id>` per player |
| `PreferredRegions` | `WestUs` |

It needs the entity token from step 1, sent as `X-EntityToken` *(accepted)*. Game
modes are PvE, PvP, Group and Tutorial. The Practice button
(`GameplayModeSelectController.RequestPracticeMode`) passes PvE and no settings, so
its cookie is just `PvE`.

### 3. Connect

`MatchContext.Connect` passes `PlayFabManager._sessionTicket` with the returned
address and port to `Connection.CreateServer`, which sets it as the connection
data. In both local logs the address was `149.28.14.38:7777`.

## What this means for BRAW-10

- The bot uses an account the user makes. `python -m brawlin login` signs in once with
  `LoginWithEmailAddress`, then links a random token with `LinkCustomID`, sent with
  the session ticket as `X-Authorization` *(accepted)*. The client's "remember me"
  does the same.
- Later logins use `LoginWithCustomID` with that token and `CreateAccount` false, so
  the bot never creates an account.
- The token does not need to be sniffed or copied from the real client.

## Permission and limits

The server's administrator gave permission on 2026-12-24 to develop and test a bot
there, on these terms:

- **Practice mode only** for now; multiplayer lobbies need to be arranged first.
- Reasonable connection frequency and server load.

The code keeps to them: `login.py` can only ask for Practice and only accepts the
community server's address, `RandomBot` leaves if a second person is in the game
(Practice opponents are always `bot-1` to `bot-7`), and `python -m brawlin play`
plays with three seconds between moves, about as fast as the person in our captures.
`--people` makes it stay when there are people, for one game at a time. It is only for games that
the administrator agreed to, and does not ask for such a game. `--pace` can go down to one
second, which also needs their word first. It plays one game, or with `--games` up to 30, one after another with a minute
between them. Logins are never retried. A lost game connection is
rejoined at most three times per game, after 2, 10 and 30 seconds, and not at all if
the server turns the bot away.

## Still unknown

- Whether step 2 can be skipped. It may be how the server learns the game mode.
- How long a ticket lasts. It can be reused: one run of the client opened seven
  connections with the same ticket.

## Keep private

`Player.log` prints the session ticket in plain text. The server also echoes it
back as `ConnectionInfo.SessionId`, so every `record_*.txt` and every packet
capture contains it. Don't share or commit any of them.
