# How the client logs in

Traced on 2026-12-24 from the installed client only (IL2CPP metadata,
`GameAssembly.dll`, `resources.assets`) and the game's own `Player.log`. No
request was sent to the server. Items marked *(inferred)* were not read directly.

## Short answer

The token in the UDP connection request is the **PlayFab session ticket**: the
`SessionTicket` field of the login response, sent as ASCII. The fan server
imitates PlayFab's client API, so a headless client needs one HTTPS login, and
probably one HTTPS server request, before it opens the UDP connection.

## Sequence

| Step | Call | Notes |
|---|---|---|
| 1 | `POST /Client/LoginWithSteam` or `/Client/LoginWithCustomID` | returns `SessionTicket`, `EntityToken`, `PlayFabId` |
| 2 | `POST /MultiplayerServer/RequestMultiplayerServer` | returns the game server's address and port |
| 3 | UDP connect, then connection request | token = `SessionTicket` |

The base URL is `https://sbb-cs.mgn.pub:8443`, set in `PlayFabSharedSettings` with
title id `10282`. Bodies are JSON *(inferred from the stock PlayFab SDK)*.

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
| `BuildAliasParams.AliasId` | looked up by environment; value not extracted |
| `SessionId` | new guid |
| `SessionCookie` | game mode, then any settings, as `Mode\|Setting:value` |
| `InitialPlayers` | `title_player_account!<entity id>` per player |
| `PreferredRegions` | `WestUs` |

It needs the entity token from step 1, sent as `X-EntityToken` *(inferred)*. Game
modes are PvE, PvP, Group and Tutorial. Practice is presumably PvE *(inferred)*.

### 3. Connect

`MatchContext.Connect` passes `PlayFabManager._sessionTicket` with the returned
address and port to `Connection.CreateServer`, which sets it as the connection
data. In both local logs the address was `149.28.14.38:7777`.

## What this means for BRAW-10

- `LoginWithCustomID` needs neither Steam nor the game running, so it suits a
  headless client, with one fixed custom id for a dedicated bot account.
- The token does not need to be sniffed or copied from the real client.

## Still unknown without contacting the server

- Whether the fan server accepts `LoginWithCustomID`, and whether it wants new
  accounts created that way. **Ask the operator first.**
- Whether step 2 can be skipped. It may be how the server learns the game mode.
- How long a ticket lasts. It can be reused: one run of the client opened seven
  connections with the same ticket.

## Keep private

`Player.log` prints the session ticket in plain text. The server also echoes it
back as `ConnectionInfo.SessionId`, so every `record_*.txt` and every packet
capture contains it. Don't share or commit any of them.
