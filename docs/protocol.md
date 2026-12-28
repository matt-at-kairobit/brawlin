# Storybook Brawl protocol

Client 0.74.16 "Atlantis", fan server, UDP 7777, plaintext. TCP 8443 is the
encrypted login API, described in [login.md](login.md).

**How we know this.** Names, field order and enums come from the client's IL2CPP
metadata. Layouts were then checked against one full practice game (2026-12-14):
all 1,418 named messages decode with no unread bytes. Anything weaker is listed
under [Open questions](#open-questions).

The code is the exact reference: [`transport.py`](../brawlin/transport.py),
[`enet.py`](../brawlin/enet.py),
[`netcode.py`](../brawlin/netcode.py), [`protocol.py`](../brawlin/protocol.py).

## 1. Transport: ENet

The ENet-CSharp fork. It differs from stock ENet in the header: **bit 14** of the
peer id is the sent-time flag (bit 15 in stock ENet), so a stock library will not
interoperate unchanged.

| Item | Value |
|---|---|
| Connect | 1 channel, MTU 1280, window 65536, unlimited bandwidth |
| Throttle | interval 5000, acceleration 2, deceleration 2 |
| Handshake | client CONNECT, server VERIFY, client ACK |
| Addressing | VERIFY assigns a peer id and a 2-bit session number; every later client header is `peer \| session << 12` |
| ACK | echoes the sequence and the 16-bit send time; repeats are acknowledged again |
| Resend | after round trip + 4 × variance, doubling each time |
| Give up | 32× the first delay and at least 5 s, or 30 s |
| Game messages | reliable, channel 0, sequence starts at 1 |
| Large messages | reliable fragments, joined before decoding |
| Keep-alive | client PING after 0.5 s without hearing from the server |
| Close | client DISCONNECT, sent once |

## 2. Envelope: Unity Netcode for GameObjects

```
u16 message count, then per message:
  packed type | packed body length | body
```

A packed integer is `(value << 2 | extra bytes)`, little-endian, 1 to 4 bytes.

| Type | Meaning | Body |
|---|---|---|
| 2 | Connection approved (server) | u64 client id, i32 tick, i32 scene object count |
| 3 | Connection request (client) | u64 config hash, i32 length, ASCII session token |
| 6 | Named message | u64 name hash, payload |
| 12 | Snapshot (client, unsequenced, one per tick, 30/s) | i32 tick, u16 sequence from 0, 12 zero bytes (empty lists) |

The name hash is xxHash32 of the message name, widened to 64 bits.

The server's messages are all `QueueActionRPC`, except another player's emote: that comes as
action 25 under the hash `0xa31f7e3b`, whose name we do not know.

## 3. Client commands

Each payload starts with 8 zero bytes.

| Name | Rest of payload | Use |
|---|---|---|
| `MoveCard` | action 13 (below) | buy, play from hand, reposition |
| `CastSpell` | action 14 (below) | cast a shop spell, optional target |
| `SellCard` | guid | |
| `Roll` | none | |
| `Lock` | bool | freeze or unfreeze the shop |
| `Brawl` | none | end the shop turn |
| `SelectChoice` | guid, 1 zero byte | highlight a hero or treasure |
| `ConfirmChoice` | guid, guid of the treasure it replaces or zeros, u8 skip, 1 zero byte | take it, or skip |
| `Concede` | none | leave |

This replaces the earlier notes, which read the packed length as part of a 4-byte
opcode and the last hash byte as a subtype. What they called BUY is `MoveCard`
(also used to reposition), and PLAY is `CastSpell`.

## 4. Server actions

Everything arrives as the named message `QueueActionRPC`: u16 action type, u64
timestamp (always 0), then the fields. Strings are an i32 length plus UTF-16LE.
Arrays are an i32 count. Objects inside arrays have a leading is-null byte.

| Id | Action | Fields |
|---|---|---|
| 1 | ConnectionInfo | session, build, server ip, card database |
| 2 | AddPlayer | player |
| 3 | PresentDiscover | text, can skip, skip value, cards, replacement cards |
| 4 | PresentHeroDiscover | text, can skip, hero choices |
| 5 / 6 / 8 | ModifyGold / XP / Level | player id, i32 change |
| 7 | ModifyNextLevelXP | player id, i32 value |
| 9 | UpdateEmotes | player id, strings |
| 10 | Roll | none |
| 11 / 21 | CreateCard / UpdateCard | card |
| 12 / 16 / 27 | RemoveCard / TransformCard / Death | guid |
| 13 | MoveCard | guid, u8 zone, i32 slot |
| 14 | CastSpell | guid, target guid |
| 17 | EnterIntroPhase | none |
| 18 | EnterShopPhase | player, next opponent id, i32 round, i32 gold per turn |
| 19 | EnterResultsPhase | player, 7 x i32 rewards, characters, treasures |
| 20 | UpdateLocked | bool |
| 23 | PlayFX | source guid, name, target guids |
| 24 | UpdateTurnTimer | i32 seconds, bool enabled, f32 time |
| 25 | Emote | player id, emote name |
| 26 | EnterBrawlPhase | two players |
| 28 | Attack | attacker, defender, u8 melee/ranged, u8 intensity |
| 29 | DealDamage | target, source, i32 amount |
| 33 | BrawlComplete | bool draw, i32 damage, winner id, loser id |
| 34 | PlayVO | voice line name |

**Card:** guid, i32 template, has-delta byte, six bools (locked, targeted, golden,
movable, makes pair, makes triple), u8 zone, six i32 (slot, cost, attack, health,
counter, damage), nullable subtypes, keywords and valid targets, guid again, owner
id, then art, name and frame overrides.

**Player:** eight i32 (health, gold, xp, next-level xp, level, place, win streak,
treasures), i16 alignment, id, name, has-hero byte, hero guid, i32 hero template.

**Zones:** 0 none, 1 character, 2 spell, 3 treasure, 4 hero, 5 hand, 6 shop,
7 graveyard, 8 system.

**Results:** `placement` is the final result. The player's own `place` is the standing
before the last brawl, so the two can differ. Leaving before round 1 also sends
this action, with placement 2 and full health.

Combat is scripted by the server: every attack, damage and death is sent, so the
client simulates nothing.

## 5. How state changes

[`state.py`](../brawlin/state.py) keeps the current game up to date using these
rules, checked against 166 recordings:

- **Shop phase:** the server sends every card we own again, with the same ids, so
  anything not sent again is gone. Heroes are only sent when they change.
- **Combat is decided before it is shown:** the players in EnterBrawlPhase already
  have their health from after the fight. Their gold is from the end of the shop.
- **Combat cards** are copies with new ids. They are never cleaned up, only abandoned.
- **`movable`** says whether we can use a card now. A shop card we cannot afford is
  never movable, but an affordable one may still be blocked for other reasons.
- **`valid targets`** lists what a spell can be cast on; null means it takes none.
- **Choices:** taking a card creates it with the same id. Skipping only shows up as
  a gold change equal to the skip value. When a treasure replaces another, the old
  one is removed first, and that can pay gold too.
- **Changing hero** mid-game gives the hero a new id.
- **Rejoining** a game starts with another ConnectionInfo, then all players, heroes
  and a full shop phase.

## Losing the connection

Read from the client's code (`MatchContext.onClientDisconnected`,
`Connection.Reconnect`) and one recording of a real rejoin. The bot's version has only
been tested against the fake server.

- The client reconnects at once, to the same address and port with the same session
  ticket. It does not ask for a new server.
- It does not reconnect after the results or after conceding. If a new connection
  drops before any game message arrives, it gives up.
- The server keeps the seat, and the game goes on: in the recording the player left in
  round 13 and came back in round 14 with the same board and treasures.
- Not known: how long the seat is kept, what happens to a pending choice, and what the
  server sends to a player who was knocked out while away.

## Choices and legal moves

Checked against four captures with both sides and all the recordings; the code is
[`moves.py`](../brawlin/moves.py).

- **Taking a card** is `SelectChoice` then `ConfirmChoice`. With three treasures
  held, `ConfirmChoice` also names the one to replace.
- **Skipping** is a single `ConfirmChoice` with no card and the skip byte set.
- **Buying** works while there is a free slot on the board or in hand; a card in the
  way is pushed aside. With no room, only a card that completes a triple can be
  bought. Dropped on the hand or the board, it passes through the hand and merges.
- **Moving a card from the board onto an occupied hand slot** is refused: the server
  answers with a MoveCard back to where it was. This was seen once.
- **At the end of a game** the client sends `Concede` to leave the results screen.
- **Two matches in one capture** are two connections, and sequence numbers restart.

## 6. Game recordings

The client writes every match to `record_<guid>.txt` in
`%USERPROFILE%\AppData\LocalLow\Good Luck Games\Storybook Brawl`: one line of
version text, then the server actions from section 4 back to back, starting at the
u16 action type. All 166 recordings checked on 2026-12-24 decode completely.

They have no timing and no client commands, so the log works out the player's
actions from the server's side:

| Player action | What the server sends |
|---|---|
| Buy | ModifyGold, then MoveCard out of the shop |
| Play, reposition | MoveCard, then one for any card pushed out of that slot |
| Cast | CastSpell |
| Sell | RemoveCard from board or hand, then ModifyGold |
| Paid roll | ModifyGold, then Roll |
| Freeze | UpdateLocked |

On the two captures that have both sides, the actions worked out this way match the
player's real commands, apart from choices and moves the server put back. **Recordings contain the session ticket**, so do not
share them.

## 7. Card catalog

A card's `template` is the `UUID` of its `CardParams` record in
`sharedassets1.assets`. The list holds 422 records, 7 of them blank placeholders.
In the reference game 98 of 100 shop cards matched the catalog's cost and stats;
the other two were the same card, Crafty, offered at 4/4 instead of 2/2.

## Open questions

- **Action ids 15, 22, 30, 31 and 32** have not been seen. The metadata has
  unplaced classes for SelectCard, ShopkeeperText, ToggleRollEnabled and
  ToggleLockEnabled. Decoding one now reports an error.
- **Action 35** follows every EnterBrawlPhase, always 0, and matches no known class.
- **Subtype and keyword overrides** have always been null. 16-bit elements are
  assumed from the catalog format.
- **The last byte of `SelectChoice` and `ConfirmChoice`** has only been seen as zero.
- **Casting a spell from hand** has only been seen from the server's side, in
  recordings. The bot assumes it uses `CastSpell`, as from the shop.
