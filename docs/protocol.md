# Storybook Brawl protocol

Client 0.74.16 "Atlantis", fan server, UDP 7777, plaintext. TCP 8443 is the
encrypted login API and is not covered here.

**How we know this.** Names, field order and enums come from the client's IL2CPP
metadata. Layouts were then checked against one full practice game (2026-12-14):
all 1,418 named messages decode with no unread bytes. Anything weaker is listed
under [Open questions](#open-questions).

The code is the exact reference: [`enet.py`](../brawlin/enet.py),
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
| Game messages | reliable, channel 0, sequence starts at 1 |
| Large messages | reliable fragments, joined before decoding |
| Keep-alive | client PING about every 0.6 s |
| Close | client DISCONNECT |

## 2. Envelope: Unity Netcode for GameObjects

```
u16 message count, then per message:
  packed type | packed body length | body
```

A packed integer is `(value << 2 | extra bytes)`, little-endian, 1 to 4 bytes.

| Type | Meaning | Body |
|---|---|---|
| 2 | Connection approved (server) | 16 bytes |
| 3 | Connection request (client) | u64 config hash, i32 length, ASCII session token |
| 6 | Named message | u64 name hash, payload |
| 12 | Time sync (client, unsequenced, about 29/s) | i32 tick, i32 previous tick, 10 zero bytes |

The name hash is xxHash32 of the message name, widened to 64 bits.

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
| `ConfirmChoice` | guid, 18 zero bytes | take it |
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
| 26 | EnterBrawlPhase | two players |
| 28 | Attack | attacker, defender, u8 melee/ranged, u8 intensity |
| 29 | DealDamage | target, source, i32 amount |
| 33 | BrawlComplete | bool draw, i32 damage, winner id, loser id |

**Card:** guid, i32 template, has-delta byte, six bools (locked, targeted, golden,
movable, makes pair, makes triple), u8 zone, six i32 (slot, cost, attack, health,
counter, damage), nullable subtypes, keywords and valid targets, guid again, owner
id, then art, name and frame overrides.

**Player:** eight i32 (health, gold, xp, next-level xp, level, place, win streak,
treasures), i16 alignment, id, name, has-hero byte, hero guid, i32 hero template.

**Zones:** 0 none, 1 character, 2 spell, 3 treasure, 4 hero, 5 hand, 6 shop,
7 graveyard, 8 system.

Combat is scripted by the server: every attack, damage and death is sent, so the
client simulates nothing.

## 5. Card catalog

A card's `template` is the `UUID` of its `CardParams` record in
`sharedassets1.assets`. The list holds 422 records, 7 of them blank placeholders.
In the reference game 98 of 100 shop cards matched the catalog's cost and stats;
the other two were the same card, Crafty, offered at 4/4 instead of 2/2.

## Open questions

- **Where the session token comes from.** The client sends it in the connection
  request after getting it over TLS on 8443. A headless client needs this.
- **Action ids 15, 22, 25, 30, 31, 32 and 34** have not been seen. The metadata has
  unplaced classes for SelectCard, Emote, PlayVO, ShopkeeperText,
  ToggleRollEnabled and ToggleLockEnabled. Decoding one now reports an error.
- **Action 35** follows every EnterBrawlPhase, always 0, and matches no known class.
- **Subtype and keyword overrides** have always been null. 16-bit elements are
  assumed from the catalog format.
- **Results placement** read 7 when the player finished 8th. It may count from 0.
- **`SelectChoice` and `ConfirmChoice` padding** has only been seen as zeros.
