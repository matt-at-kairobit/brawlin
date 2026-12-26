# How the bot spends its gold

[`policy.py`](../brawlin/policy.py) decides what `ShopBot` does in the shop. It copies
our own player, who finished first in 58 of the 95 recorded games it was built on.

## The economy, as recorded

- **Gold does not carry over.** You get one more each round, from 2 up to 12 in round 11.
  Our player ended 96% of turns before round 12 with none left.
- **Levels cannot be bought.** Each round gives 1 experience and 3 make a level, so level
  6 comes in round 13 at the latest. A few spells give 1 more. There is no such thing as
  saving up or paying to level.
- **Selling** gives 1 gold for most characters, upgraded ones included.
- **One spell a round**, unless the spell says you can cast another.

So the choice between strength now and strength later comes down to when to stop buying
what is there and start rolling for something better:

| Round | Characters on the board | Rolls | Purchases | Sales |
|---|---|---|---|---|
| 2 | 2.3 | 0.2 | 1.4 | 0.1 |
| 4 | 5.7 | 0.3 | 2.1 | 0.3 |
| 6 | 6.8 | 1.5 | 2.3 | 0.8 |
| 8 | 7.0 | 2.8 | 2.4 | 1.3 |
| 10 | 6.9 | 4.6 | 2.2 | 1.3 |

## The decision

Each purchase, spell and roll gets a value, and the highest is done. Then it looks again.
The weights are in [`habits.json`](../brawlin/habits.json).

| Buying a character | Value |
|---|---|
| Completes a triple | 4.4 |
| Makes a pair | 2.2 |
| Each level | 1.4, and 0.3 more until we are level 4 |
| Each gold it costs | -1.2 |
| Strength gained, compared with a typical card on the board | 1.35 |
| Each character of its largest tribe on our board, not counting Good and Evil | 0.2 |
| Grows every round (Happy Little Tree, Wizard's Familiar, Spell Weaver) | as 2 more strength gained |
| Quest, unless it needs a tribe we lack | 2.8 at the start, falling to 0 in round 16 |
| The card itself, from how often our player bought it | -1.3 to 3.4 |
| Its place on the tier list, until we are level 4 | 0.2 for A, 0.4 for S, down to -0.4 for D |
| Having to sell something first | -0.5 |

| Other options | Value |
|---|---|
| Roll | 0.7 in round 1, rising to 4.8 in round 12 |
| ...losing a pair or triple we cannot afford yet | 1.7 less |
| Cast | 1.9 at first, rising to 2.4 in round 12, plus a value for the spell itself |
| ...gives experience | 1.5 more |
| ...free, and allows another spell | 2.9 more |
| ...one of our characters likes spells | 0.5 more |

**With two or more empty slots, characters come first**: if one is affordable, it does not
roll. It pays for a spell only if that leaves gold for as many characters as before, or if
the spell itself brings characters:

- **Roll the Dice** gives one from the shop, if there is room.
- **Shrink Drink** makes them all cheaper. In round 1 that means none now, but three from
  the locked shop next round. It is cast only if we get more characters by the end of the
  next round, and a shop with cheaper characters is locked while the board has room.

At first this rule ruled out every paid spell. That kept the bot from casting Roll the Dice,
which our player took 37 of the 38 times they could in rounds 1 to 5. Changing it raised the
agreement in rounds 1 to 6 from 57% to 59%. In 300 simulated games it won 2 points more
fights in rounds 2 to 6 (give or take 1) and kept 0.8 more health (give or take 0.6).
Shrink Drink made no difference there.

**When behind, upgrades come first.** We are behind with 15 health or less, or with less
strength than our player usually has at the end of that round. Then, if the shop has an
upgrade we can afford, the only options are upgrades, triples and free spells: no rolling
and no paying for experience. An upgrade adds at least half the strength of a typical card
on our board, and is not one our player avoids (value of at least 1). Spells that give a
character enough strength count too. This rule is also ours. Our player, behind and with
such an upgrade on offer, bought something only about 45% of the time.

With 15 health or less and no upgrade in the shop, it still does not roll its last useful
gold away: a smaller improvement (a tenth of a typical card) is bought if a roll would
leave too little gold for it.

Around that:

- **Selling** happens to make room, or to afford a triple. The first to go is not on the
  board, not half of a pair, low level and without others of its tribe.
- **Golden Chicken** is a special case. Our player buys it late as a free card, and 61% are
  sold by the next round. So it has a separate, lower value until level 4, and is among
  the first to be sold.
- **Locking** happens at the end of the turn for a triple, or for a pair or early quest up
  to round 4. With an unaffordable triple in the shop, it does not roll the last gold away.
- **The board** is filled from the hand, and a stronger card in the hand replaces the
  weakest on the board. Real positioning is BRAW-18.
- **Forbidden Fruit** (+1 gold for 2 damage) is cast only if that gold buys the character
  it wants most and could not afford otherwise, and never if it would leave 15 health or
  less. The bot once cast it with 1 health left, and once only to roll.
- **The back row** (slots 4 to 6 here, 5 to 7 on screen) is for Support, which does nothing
  elsewhere, then Darkwood Creeper, which only works while it lives, then Ranged. Before
  the turn ends, they trade places with whoever needs it less.
- **Treasures** go by strength gained. With three already, what the old one gives counts
  against the new one, and without a real improvement it skips for the gold. A bonus for a
  tribe we do not have counts for nothing. **Characters offered as a reward** by the values
  above without cost and strength. **Heroes** are picked at random.

- **Transforming** is only for a character that is worse than what it becomes on average.
  The new one keeps what the old one had gained, and stays golden. Half of a pair is never
  transformed. If nobody gains, the spell is not cast. Our player's own transformations
  pass this in 81 of 91 cases.

### Where the card values come from

Broad categories such as "gives gold" were not good enough: see the first live game below.
Tested on games left out when choosing the weights, this is how often the favourite among
the characters was the one our player bought, below level 4:

| Card values from | Same card |
|---|---|
| Categories | 60% |
| Categories and tier lists | 63% |
| A value for each card | 65% |
| Both, as used | 65%, with a slightly better fit |

The tier lists are TierMaker's, read on 2026-12-24: level 2 is the average of 4 people,
levels 3 and 4 are one person each. There are none for levels 5 and 6.

## How well it matches

On 7,159 recorded decisions with more than one option, it picks exactly what our player
did 67% of the time, against 20% by chance. That includes which card. On games left out
when choosing the weights, the figure is the same.

That is without the rule about upgrades, which departs from our player on purpose. Counting
also the decisions where a rule leaves one option (7,650), it is 69% without that rule and
62% with it.

Whole turns matter more than single moves. In an offline stand-in for the shop (real cards
and prices, spells without effect), the number of characters on its board:

| Round | Our player | First version | Now |
|---|---|---|---|
| 2 | 2.3 | 2.0 | 2.0 |
| 4 | 5.7 | 4.6 | 5.7 |
| 6 | 6.8 | 6.5 | 7.0 |

And the strength of that board, over 60 simulated games:

| Round | Without the rule about upgrades | With it |
|---|---|---|
| 6 | 41 | 43 |
| 8 | 55 | 66 |
| 10 | 72 | 103 |
| 12 | 93 | 157 |

Compare the columns with each other only. Without working spells, treasures and quests,
both stay far below a real board (173 for our player in round 10).

## Live games

The first version played one Practice game on 2026-12-24 and finished 8th, out in round 7
after losing every fight. It opened with Kitty Cutpurse, because of a bonus for cards that
give gold which was really about Golden Chicken. In round 5 it spent 4 of 6 gold on an
experience spell with three empty slots, and in round 6 it rolled three times with a gap.
The values for each card and the rule about empty slots are the answer to that.

The second version finished 6th the same day, out in round 10 with two wins and a draw. It
transformed its best card, a 5/5 Frog Prince, into a 5/1. From round 6 its board fell
behind (55 in round 7, against 91 for our player), because it rolled past upgrades and
spent 5 of 8 gold on experience. The rules for transforming and for upgrades followed.

The third version, with those rules, finished 3rd the same day, out in round 14 with eight
wins and six losses. It fell to 3 health in round 7, then won six fights in a row. Its
strength was 107 in round 8 and 189 in round 10, against 118 and 173 for our player. After
that it grew slowly (219, 233, 268, 272), and it spent most of rounds 12 and 14 rolling.

## Limits

- **Three live games, one for each version, prove little**, and matching a good player is
  not the same as playing well. [win-rate.md](win-rate.md) is how to measure that.
- With low health and no upgrade in the shop, it may still pay for experience.
- Strength does not see everything a card does, so an upgrade can be a wrong one.
- Our player is copied from whole games, won and lost, in all kinds of lobbies.
