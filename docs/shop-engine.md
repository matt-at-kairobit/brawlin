# The shop engine

[`shop.py`](../brawlin/shop.py) plays the shop in memory: offers, gold, levels, upgrades,
treasures and spells. [`game.py`](../brawlin/game.py) uses it for [whole games](game.md).

```python
stock = Stock(catalog)  # once, for any number of games
shop = Shop(stock, hero, random.Random(1))
shop.next_round()
while not shop.done:
    shop.apply(policy.choose(shop.state, legal_moves(shop.state, catalog)))
```

`shop.state` is the same `GameState` that the server's messages build up, so both bots
play here unchanged. A game of 14 rounds takes them about half a second, most of it their
own thinking. What each card does is in [`shop_cards.py`](../brawlin/shop_cards.py).

## How well it matches the real game

[`shop_replay.py`](../brawlin/shop_replay.py) does what the player did in a recorded turn
again, with chance taken from the recording. After every action it compares all that the
server showed: gold, level, every card, its attack, health, cost and marks. After a
difference it goes on from the recording.

| 18,087 recorded actions | the same |
|---|---|
| Buy | 3,441 of 3,491 (99%) |
| Move | 4,858 of 4,874 (99.7%) |
| Sell | 1,684 of 1,693 (99%) |
| Lock | 398 of 398 |
| Roll | 5,386 of 5,556 (97%) |
| Cast | 1,146 of 1,211 (95%) |
| Pick or skip a treasure or hero | 804 of 864 (93%) |
| **All** | **17,717 (98.0%)** |

The rules were worked out from these same recordings, so expect slightly less on new
ones. What earlier fights gave to new characters is read from the first shop of a turn.

From one turn to the next (1,440 times), 1,082 starts are the same in gold, experience,
level and shop. Nearly all of the others come from the fight in between, which this check
leaves out. [game.md](game.md) has the one that includes it.

How often each level is offered agrees with 25,000 recorded cards within 2 points for
characters, and within 5 for spells, of which there are far fewer. At level 6:

| Level of the character | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Recorded | 21.7% | 21.2% | 29.3% | 16.1% | 11.7% |
| Engine | 22.4% | 22.2% | 27.9% | 15.6% | 11.9% |

## Rules, as measured

**Rounds**
- Gold is the round plus 1, up to 12, and does not carry over.
- Everyone starts at level 2 and gets 1 experience each new round. 3 make a level, up to
  level 6.

**Offers**
- The size of the shop depends on the round, not on the level: 3 characters in rounds 1
  and 2, 4 in rounds 3 to 6, 5 from round 7. There is one spell.
- Any character up to our level is equally likely, except that those of level 6 turn up
  0.7 times as often.
- There is no shared pool that runs out. In 34,226 recorded offers from 191 games, characters
  with 3 to 5 copies on the last seen boards of living opponents came up 0.98 ± 0.04 times as
  often as others, and with as many copies of our own 0.95 ± 0.08 times (an upgraded one counts
  as 3). A pool of 30 copies of each or fewer does not fit; a very large one cannot be ruled out.
- A quest character is not offered while we have it, nor after its quest is finished.
  Spells that give experience are not offered at level 6.
- A locked shop keeps its cards and fills the gaps. Rolling unlocks it.

**Room**
- A card bought onto another one pushes it to the first free place in the hand. If the
  hand is full, a card that completes an upgrade merges at once; otherwise the other one
  goes to the board.

**Upgrades**
- 3 copies make an upgraded one. 2 are enough for Nian, for King Midas, for Royals with
  Sky Castle and for Animals of level 2 with Wonder Waddle. Puff Puffs never upgrade.
- It has all that the copies had gained, and stands where the bought one was put.
- It brings a choice of 3 treasures, all of the level of the character. Skipping them
  gives 2 gold.

**Bonuses** for "your characters" also show on cards in the hand and the shop, unless they
depend on the place on the board.

**Heroes** with rules of their own:

- **The Fates**: a copy of the first character we ever buy comes with every round, in the
  last slot for characters that is filled, until we have the upgraded one. Rolls do not
  bring it. If it is a Lonely Prince that becomes a Frog Prince, that one comes.
- **Mad Catter**: a random character in the new shop gets our level as attack and health
  with every roll. Free Roll counts.
- **Apocalypse**: on reaching level 6, also in the middle of a turn, our board and hand are
  gone without any gold for them, and seven different characters of level 6 take the board.
- **The Sphinx**: a spell that we have cast before costs nothing. After Mask became The
  Sphinx, those cast earlier counted too (all 25 times in a recording).

The Fates and The Sphinx were seen in recordings. The rules of Mad Catter and Apocalypse
come from a player, and no recording of ours shows them from the inside.

## What is missing

- `Shop.unknown` names cards that matter in the shop and that the engine ignores: Black
  Prism, Snow Angel and Croc Bait. For some of these a part works.
- Late rounds are less exact (97% from round 10) than early ones (99%). What is left is
  mostly bonuses of a few points on cards in the shop.
