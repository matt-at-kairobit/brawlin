# The value network

It answers one question: with everything this player has now, how will the game end for them?
The [search](fast-engine.md) needs that where its tries end. Until now the critic from
[training](training.md) answers it, from a summary in which cards have lost their stats and
their places. This network sees everything ([why](search-training.md#nothing-about-the-state-gets-lost)).

    python -m brawlin value --hours 8 --device cuda:0

It needs numpy, torch, the [compiled engine](fast-engine.md) and `data/cards.json`. It plays
its own games, offline.

## What it sees

[`tokens.py`](../brawlin/tokens.py) turns a shop into one row of numbers for the player and one
for each thing:

- the hero, every card on the board, in the hand and in the shop, and every treasure
- each option of a choice that waits for an answer
- what is remembered: spells cast this round, free spells, finished quests, cards that come
  with the next round

A card's row says which card it is, plain or upgraded, its zone and slot, and all that belongs
to this one card: lasting stats, bonuses until the next fight, changed tribes and price, its
counter, and what it turns back into. What the table makes of it is there too: the attack,
health and cost that are shown. At the start of a round there are 14 rows on average, and 30 were
the most in 69 games.

The network has a vector of its own for each card, plus one for its name, which plain and
upgraded cards share, plus one made from what the catalog and the card's text say.

**Nothing gets lost.** The tokens are shuffled and the state is rebuilt from them, and every
number of it has to be the same:

| Positions | | Different |
|---|---|---|
| Every action in the 172 recordings of the game | 20,017 | 0 |
| Every decision of 69 league games, a tenth of the moves by chance | 88,966 | 0 |

A test does the same for made-up tables, and for the numbers that go into the first
layer. One thing is not told: the order in which the cards came to the table. The engine keeps
it, but it is not shown to a player.

The player's row also has the [moves left](game.md#the-time-for-a-turn) in this turn. A network from
before that was added still works, and ignores it until it learns more.

What other players have is not in it, as we decided for now. It would help late in a game: with
three players left, the worst that can happen is third place.

## How it learns

- The trained player plays for everyone in the engine. One decision in ten is left to chance,
  by how likely it finds each option. That gives three or four unusual moves in a game, since a
  search also asks about positions the player would avoid.
- The network sees the start of rounds, half of them, and learns the chances of the eight
  places. The value is what those places are worth, as in training: first counts double.
- Games are played all the time and used once, so it cannot learn them by heart. The 1,000
  games of the check are never learned from.
- Progress is in `data/value.pt` and saved 40 times. The same command goes on from there until
  `--hours` have been trained in all. The steps get smaller towards the end, so give the whole
  time at the start.

It is a transformer with 8 layers of width 320, about 10M parameters (`--layers`, `--width`).

## Reading the progress

`explained` is how much of the differences in reward it can predict, by round: 1 is all, 0 is
no better than always expecting the average. Chance decides much, so 1 is out of reach. The
first two lines say the same of the critic, which is what it has to beat. `fitted` is the
critic after the best correction for each round, since it learned from games against others.

`waiting for games` is the share of the time that the GPU had nothing to do. If it is high, use
more `--workers` or a higher `--keep`. If it is about 0, a lower `--keep` gives more different
games.

## First try

A small network (3 layers of width 96) after 13 minutes on the Windows computer without a GPU,
2,312 steps of 256 positions. Explained on 200 games that neither had seen:

| Rounds | Critic | Critic, fitted | Small network |
|---|---|---|---|
| 1-7 | 0.03 | 0.08 | **0.11** |
| 8-14 | 0.34 | 0.38 | **0.45** |
| 15+ | 0.21 | 0.27 | **0.31** |
| all | 0.24 | 0.28 | **0.33** |

## The first long training

The full size, 2 hours on one RTX 3060: 37,281 steps of 1,024 positions from 680,040 games, none
failed. It learned before turns had a [limit](game.md#the-time-for-a-turn). On 1,000 games it had
not seen:

| Rounds | Critic | Critic, fitted | Network |
|---|---|---|---|
| 1-7 | 0.02 | 0.08 | **0.14** |
| 8-14 | 0.34 | 0.37 | **0.48** |
| 15+ | 0.24 | 0.28 | **0.37** |
| all | 0.24 | 0.28 | **0.36** |

After 15 minutes it had 0.34, and in the last 15 nothing changed. More of the same would hardly help.

## Does the search play better with it?

    python -m brawlin duel network critic --games 400 --device cuda:0

Four seats search with the network and four with the critic, by the rule of [`ahead`](ahead.md): up
to 3 options, 16 worlds for each. Every game is played twice with the seats swapped. `places ahead`
is how much better the first side ends on average, and `margin` is how far chance may have moved
that. `trained` is a side that does not search. `--first` starts with other games.

Yes. In 400 games (200 pairs) with the network of the first long training, none failed:

| | Network against critic |
|---|---|
| Places ahead | **0.715 ± 0.147** |
| Share of the wins (0.5 is even) | 0.625 |
| Decisions changed by the search | 22.4% against 22.7% |

Both sides change the player's choice about as often, so the gain comes from choosing better, not
from choosing differently more often. The network did not know the moves left yet.
