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
engines know (37 of 43), and after 40 rounds health decides.
A spell that comes with no room in the hand is lost: the recordings never show one on the board.

## The time for a turn

Practice has no turn timer, but a game against people does. With The Holy Grail and 1,000 gold
that makes all the difference: without a timer one can roll for a nearly perfect board. So the
engines give every turn the moves that there is time for against people (`moves_in` in
[`moves.py`](../brawlin/moves.py)): 35 in round 1, 10 more each round, and 90 from round 7 on.

That is one move for each second of the timer. 26 of the 172 recordings have it on:

| Round | 1 | 2 | 3 | 4 | 5 | 6 | 7 and later |
|---|---|---|---|---|---|---|---|
| Seconds, median | 36 | 45 | 55 | 65 | 75 | 86 | about 90 |

One move a second is what our player expects to manage when hurrying. In their longest recorded
turn, without a timer and without hurry, a move took 1.7 seconds. None of the recorded turns with
1,000 gold had a timer.

The timer starts when our own fight is over, and the round ends for everyone at once, so a long
fight takes time from the shop. In a captured game against people (`people-1`) the two together
grew from 36 seconds in round 1 to about 100 in round 6 and 120 in round 12. In a game with a timer
the [bot](../brawlin/bot.py) goes by that, not by `moves_in`:

- The server sends a fight as it is shown, and opens the shop after it. The bot then waits 2 more
  seconds.
- It makes a move each second. The moves left are those that fit before the last 3 seconds, at
  most as many as `moves_in`, because the networks know no more than that.
- It does not end its turn, but waits for the timer. We have not seen what ending it early does
  among people.

Every move counts the same, also moving someone on the board. When the moves left are only enough
to put everyone in their place, lock and end the turn, our players stop shopping and do that. If the
moves run out, the turn is over as it is.

Normal turns are far from the limit. Of 17,910 turns in league games, 18 came near it, and those
were all the turns with 100 gold or more. In 360 made-up turns with 1,000 gold, every player ended
its turn in time.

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

- `Game.unknown()` names other cards on the table that an engine ignores, such as Monster
  Book. They can still be bought, and then do nothing special.
- Players do not see each other's health or boards, as we decided for now.
