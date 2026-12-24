# How cards are scored

[`evaluate.py`](../brawlin/evaluate.py) estimates how strong a board is, and how much a
card would add to it. The unit is points of attack plus health. A second, separate
number says how good a purchase is beyond the next fight.

## Strength

For each character, added up over the board:

| Part | Points |
|---|---|
| Stats | 2 × √(attack × health), so 5/5 beats 9/1 |
| Ranged | 0.9 for each point of attack |
| Ability | 2.4 for each point its catalog stats are below par for its level |
| ...if it needs a tribe that is not on the board | 1.2 instead |
| ...if it is about gold, the shop or the hand | 0.1 instead |
| Summons with printed stats | 1.4 × the points for those stats, instead of the above |
| Ability already in the card's own stats ("+2/+2 for each Treasure") | 0 |

Characters with Support get no ability points: what they give already shows in the
stats of the cards in front of them.

Par is 3, 5, 10, 20 and 32 for levels 2 to 6, doubled for upgraded cards. The catalog
describes abilities only as text, so this assumes the designers gave a card with low
stats an ability worth the difference.

A card's gain is the board's score with it minus the score without it. That counts
constant bonuses ("Your other Dwarves have +1/+1"), supports, and what is lost by
replacing a card on a full board. Treasures also get 2.3% of the board's score for each
level. Spells are only scored when they give attack or health; for others the answer is
"unknown", not zero.

## How well it works

Checked on 2026-12-24 against 1,183 fights from round 2 on in our game recordings that
did not end in a draw. The question is how often the board with the higher score won:

| Rounds | Fights | Attack + health | This score |
|---|---|---|---|
| 2 to 5 | 323 | 75% | 80% |
| 6 to 9 | 345 | 69% | 80% |
| 10 to 13 | 308 | 62% | 80% |
| 14 and later | 207 | 66% | 87% |
| All | 1,183 | 68% | 81% |

The weights were chosen on these fights. Choosing them on four fifths of the games and
testing on the rest also gave 81%, so they are not just fitted to the examples. The two
rows about summons and stats already shown were added later and not tested that way; they
moved the total from 80.8% to 81.3%.

Tried and left out because predictions got worse: points for the health of characters
with no attack, and extra points for abilities on cards with good stats. Reading "cost"
and "hand" more carefully (Aon, Time Flies) made no useful difference.

Predicted stats after buying a card match the server's for 98% of the cards already on
the board and 84% of the new ones. Most misses depend on position.

## Long-term value

`long_term` compares characters in one shop. Its scale is its own, so do not add it to
strength. The weights describe 1,794 purchases our player made in 95 recorded games,
where they could afford at least two different characters:

| Part | Value |
|---|---|
| Completes a triple | 4.8 |
| Makes a pair | 2.5 |
| Each level | 1.3 |
| Each gold it costs | -1.1 |
| Each character of its largest tribe on our board, not counting Good and Evil | 0.27 |
| Quest, unless it needs a tribe we lack | 3.8 at the start, falling to 0 in round 16 |
| Gives gold or makes something cheaper | 0.8 |
| Cannot be put back together (Humpty Dumpty) | -0.6 |

How often each number's favourite was the card our player bought:

| Purchases | Chance | Strength | Long-term value |
|---|---|---|---|
| All 1,794 | 23% | 31% | 68% |
| The 881 with no pair or triple on offer | 24% | 33% | 51% |

On games left out when choosing the weights, long-term value gets 66% overall.

It learned one player's habits. That is not proof these were the best purchases.
Growing over time ("+1/+1 permanently") did not improve the predictions, so it is not
included. The weight for Humpty Dumpty is uncertain (-0.6, give or take 0.3).

### Tier lists

TierMaker had ranked lists for level 2 (average of 4 people, June 2022) and one person's
list each for levels 3 and 4, read on 2026-12-24. Neither number follows them. Rank
correlations, where 1 is full agreement and 0 is none:

| Level | Cards | Strength | Long-term value |
|---|---|---|---|
| 2 | 20 | -0.07 | 0.16 |
| 3 | 17 | -0.01 | -0.29 |
| 4 | 19 | 0.16 | -0.23 |

With so few cards and voters these are all close to noise, so the lists were not used to
set any weight. They rate cards on their own, while most of long-term value depends on
the board and the shop.

## What it does not do

- **Strength says little about what our player would buy**, and nothing says yet how to
  weigh it against long-term value. That belongs to BRAW-17. For treasures, its favourite
  was the one they picked 37% of the time, against 33% by chance.
- **Walls are underrated.** A character with no attack gets nothing for its stats, so
  Soltak Ancient (0/20, protects those behind it) scores 0.
- Positions, first attack, heroes, and bonuses that depend on position are not scored.
- A bonus that lasts one fight counts for 30% of a permanent one. That is a guess.

## Found along the way

- The stats the server sends already include bonuses from treasures, the hero, supports
  and other characters. Shop cards include them too.
- A support in slot 4, 5 or 6 helps slots 0-1, 1-2 or 2-3.
