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

## Private games

Traced on 2026-12-28 from the installed client (`GroupMenuPopupView`,
`GroupSceneController`, `PlayFabManager`). The game calls a private lobby a **group**;
the code people share is simply the group's name.

| Step | Who | Call |
|---|---|---|
| 1 | host | `POST /CloudScript/ExecuteFunction`, `FunctionName` `CreateGroup`, `FunctionParameter` `{displayName, groupName}` |
| 1 | guest | the same with `JoinGroup` |
| 2 | all, every 5 s | `POST /Object/GetObjects` and `POST /Group/ListGroupMembers` for the group |
| 3 | host presses Play | `POST /MultiplayerServer/RequestMultiplayerServer` (below) |
| 4 | host | `POST /Object/SetObjects`: writes `serverIp` and `serverPort` on the group |
| 5 | all | `POST /Group/AddMembers` with role `members` ("playing"), then connect over UDP as in Practice, each with their own session ticket |
| 6 | leaving | `ExecuteFunction` `LeaveGroup` with `{groupId}` |

- A group is the entity `{Id: <group id>, Type: "group"}`. Its objects are `hostId`,
  `serverIp` and `serverPort`. A guest connects when the address or port differs from
  what it first saw there.
- The host is whoever's title player id equals `hostId`; only the host can press Play.
- In the member list the role `members` means "playing", `admins` is skipped, and any
  other role's name is shown as the player's name. A client that sees itself as playing
  while in the lobby removes itself from `members` (`/Group/RemoveMembers`), which
  makes it ready again.

The server request is the one for Practice with two differences:

- `SessionCookie` is `Group|TimerActive:True|FillWithBots:True`, each `True` or `False`
  from the host's two switches.
- `InitialPlayers` lists every ready player, not only the host.

`captures/practice-lobby.pcapng` fits: seven bots as in Practice, but the turn timer is
on (36 seconds in the first round), which Practice never has. The request itself is
encrypted, so the cookie is read from the code, not seen on the wire.

Not known: the exact form of the answers to `CreateGroup` and `JoinGroup` (the client
reads the group's id and name from them), and whether the server checks
`InitialPlayers`.

### The bot as a guest

`python -m brawlin play --group NAME` joins the group that a person made under that
name ([`group.py`](../brawlin/group.py)), waits up to ten minutes for the host to press
Play, plays one game and leaves the group, also after an error or Ctrl+C. `--name` is
what the lobby shows (default `Kairobit`); the game itself shows the account's own name.
It does what the guest's steps in the table say and nothing of the host's: it cannot make
a group or start a game.

- **Each game needs a new group.** A guest notices a game because the address in the
  group changes, and this server gives every game the same address. The bot warns when
  the group already has one. The game itself has the same limit.
- Start the bot first and press Play once it is shown in the lobby: a game that started
  before the bot's first look goes unnoticed for the same reason.
- The host needs another account than the bot's.

Tested only against a stand-in on this computer (`tests/test_group.py`), not yet on the
server. The first real join has to show that the answer to `JoinGroup` is understood.

## Public games

Traced on 2027-01-02 from the installed client (`GameplayModeSelectController`,
`PlayFabManager.EnterQueue`, `MatchQueue`, `MatchmakeQueueController`). Play does not ask
for a server like Practice: it waits in a matchmaking queue named `8P_RANKED_Atlantis`.

| Step | Call | Notes |
|---|---|---|
| 1 | `POST /Client/GetPlayerStatistics` | `ELO`, `Rank` and `Crowns`, at the start of the game |
| 2 | `POST /Match/CreateMatchmakingTicket` | good for 60 seconds, returns `TicketId` |
| 3 | `POST /Match/GetMatchmakingTicket`, every 10 s | until `Status` is `Matched` (with `MatchId`) or `Canceled` |
| 4 | `POST /Match/GetMatch` | `ServerDetails` has the address and port |
| 5 | `POST /Match/CancelAllMatchmakingTicketsForPlayer` | then connect over UDP as in Practice |

- All but the first use the entity token. The ticket's attributes are
  `{latencies: [{region: "WestUs", latency: 100}], playerCount: 1, rank: N}`.
- `rank` is the ELO, at most 1800, less 300 below 500 rank points without a crown, and at
  least 0.
- The games are ranked, so the bot's account gets a rating.

`python -m brawlin play --public` does the same ([`public.py`](../brawlin/public.py)). If
60 seconds were not enough it queues again, for up to ten minutes, and it never leaves a
ticket behind: a match with nobody in our seat would spoil the game for the others.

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

On 2026-12-28 they agreed to private games with the bot (as told by the bot's owner;
no further limits were named). On 2027-01-02 they agreed to the public queue, also for many
games, with one bot in a game (again as told by the bot's owner). So never run two bots at once.

The code keeps to them: the bot asks for Practice unless told otherwise (`--group`, `--public`),
and only accepts the community server's address, `RandomBot` leaves if a second person is in the game
(Practice opponents are always `bot-1` to `bot-7`), and `python -m brawlin play`
plays with three seconds between moves, about as fast as the person in our captures.
`--people` makes it stay when there are people, for one game at a time. It is only for games that
the administrator agreed to, and does not ask for such a game; `--group` and `--public`
include it. Games with people are played at one move a second, which is also the least for `--pace`. It plays one game, or with `--games` up to 30, one after another with a minute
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
