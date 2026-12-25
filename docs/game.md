# Whole games in memory

[`game.py`](../brawlin/game.py) joins [the shop engine](shop-engine.md) and
[the fight engine](fight.md): eight players shop and fight until one is left.

```python
stock, cards = Stock(catalog), Cards(catalog)  # once, for any number of games
bots = [ShopPolicy(catalog) for _ in range(8)]
game = Game(stock, cards, bots, random.Random(1))
for seat in game.play():  # the winner first
    print(seat.place, seat.shop.hero.name, seat.out)
```

A game between eight of our bots takes about 4 seconds on one processor core, nearly all
of it the bots' own thinking. The same seeds give the same game.

## How a game goes

Measured in the recorded games:

- **Pairs.** Everyone meets the seven others once, and again in the same order while all
  eight are in. After that, those who have not met for the longest time meet.
- **An odd number left.** Someone fights the board of the last one knocked out.
- **Places** go by the round someone was knocked out, and within a round by health.

Once players are out, the server repeats opponents a little sooner than the engine does.
With 4 left, 57% of recorded opponents were those met longest ago, against 65% here.

Our own choices, not the server's: everyone gets a different random hero that both
engines know (37 of 43), a turn ends after 300 moves, and after 40 rounds health decides.

## What a fight changes

`Shop.fought` takes over what a fight leaves: damage, gold, experience, gains for good,
finished quests, cards won or stolen, treasures that were used up, and bonuses for
characters in later shops. A card won with no room in the hand or on the board waits in
slot 6 of the shop, for free.

`replay_fight` in [`shop_replay.py`](../brawlin/shop_replay.py) checks this. It takes a
recorded turn, plays the recorded fight again and starts the next round. That was
possible 892 times; in the other rounds a turn or fight did not come out right itself.

| At the start of the next round | the same |
|---|---|
| Gold, experience, level and health | 892 of 892 |
| Our characters, hand and treasures | 853 (96%) |
| Everything, with the whole shop | 795 (89%) |

The rules were worked out from these same recordings, so expect slightly less on new
ones.

## What is missing

- Six heroes: The Fates, Mordred, Mad Catter, Mihri, Apocalypse and The Sphinx.
- `Game.unknown()` names other cards on the table that an engine ignores, such as Monster
  Book. They can still be bought, and then do nothing special.
- Players do not see each other's health or boards, as we decided for now.
