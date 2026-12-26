# Learning from league games

```powershell
$env:OPENBLAS_NUM_THREADS = 4
py -3.12 -m brawlin train --minutes 45
python -m brawlin league trained learned shop royals
```

[`train.py`](../brawlin/train.py) starts with the network that copies our own player
([learning.md](learning.md)) and lets it improve by playing in memory. It never connects
to a server. Progress is kept in `data/training.npz` after every round, and the next run
goes on from there; delete that file to start over. The player that comes out,
`brawlin/trained.npz`, is `trained` in [the league](league.md).

It needs numpy with a fast matrix library, see [learning.md](learning.md).

## How it works

A round is 48 games and then a small change to the network.

- **The table**: five seats for the player that learns, one each for `shop` and `royals`,
  and one for an older version of itself. Playing only against itself, it could forget
  how to beat the others.
- **Late starts**: after each game, two shorter ones start from late moments in it (round
  12 or later). The players still in take over those boards by chance, with at least 10
  to 40 health, so that these games last longer. About 28% of the decisions it practises
  are then in round 16 or later.
- **Reward**: only the final place counts. Every place is worth the same, and the first
  counts as two places more (`FIRST`), so a build that often wins is better than one that
  finishes just as high on average but safely.
- **Trying things**: while training it chooses by chance, with the chances that the
  network gives. In the league it takes the best option of the likeliest kind.
- **Who gets the credit**: a second network, the critic, guesses the reward from what is
  on the table. A decision after which the guess goes up was better than expected and
  becomes likelier; one after which it goes down, less likely (PPO, with GAE).
- **Small steps**: no choice changes much in one round, and learning stops early when the
  player has changed too much for its own games to be a guide.

## Reading the progress

`learner`, `older`, `shop` and `royals` are average places in the training games, where
the learner still tries things out; `won` is how often it finished first. `critic` is how
much of the differences in results the critic can predict (1 is all), and `moved` how far
the player changed.

## Results

The first run, 45 minutes on 2026-12-25, was 55 rounds or 2,640 games. Average places in
the training games:

| Rounds | Learner | Won | Older self | Shop | Royals |
|---|---|---|---|---|---|
| 1-8 | 4.91 | 7% | 5.46 | 3.22 | 2.75 |
| 17-24 | 4.39 | 14% | 5.65 | 4.28 | 4.14 |
| 33-40 | 4.22 | 15% | 5.67 | 4.66 | 4.57 |
| 49-55 | 4.08 | 16% | 5.34 | 5.12 | 5.11 |

With five of the eight seats its own, the learner cannot do much better than 4 there.
Then 300 new league games, two seats for each:

| | Place | Won | Top 4 |
|---|---|---|---|
| **Trained** | 2.97 | 29% | 78% |
| Shop | 4.57 | 3% | 51% |
| Royals | 4.62 | 15% | 46% |
| Learned (where it started) | 5.84 | 4% | 25% |

It was 1.60 +/- 0.23 places ahead of `shop` and 1.64 +/- 0.27 ahead of `royals`.

### The second run

Another 150 minutes with [the new rules for places](positions.md), 167 rounds, for 10,656
games in total. It played its former self, which used the new rules too: 120 games with
four seats each, and 120 with two seats for each of four players.

| | Place | Won | Top 4 | Behind it |
|---|---|---|---|---|
| **Trained, 10,656 games**: four seats | 3.91 | 21% | 60% | |
| Trained, 2,640 games: four seats | 5.09 | 4% | 40% | 1.18 +/- 0.29 |
| **Trained, 10,656 games**: two seats | 3.23 | 29% | 73% | |
| Trained, 2,640 games: two seats | 4.15 | 12% | 58% | 0.92 +/- 0.41 |
| Royals: two seats | 5.14 | 8% | 36% | 1.91 +/- 0.40 |
| Shop: two seats | 5.47 | 2% | 33% | 2.24 +/- 0.37 |

It keeps fewer characters it does not play in the hand from round 8 on (1.7, was 2.4). It
fights with an empty place more often (7% of those rounds, was 2%), but seldom with a
character in the hand that could fill it (1%).

From round 10 on it now has Wombats in Disguise in 55% of its boards (was 20%), Friendly
Spirit in 58% (34%), Shadow Assassin in 57% (30%), Baba Yaga in 40% (22%) and Wretched
Mummy in 27% (14%): characters that leave something behind when they die, next to
Slay. It uses Sporko less.

The engine is a little less sure about its new favourites: from round 9 on, recorded
fights with Wombats in Disguise come out exactly the same in 71% (of only 28), and with
Friendly Spirit in 78% (of 73), against 85% for all.

Its first three Practice games, on 2026-12-25, ended in places 2, 1 and 2:

| Rounds | Fights won | Of |
|---|---|---|
| 1-7 | 2 | 21 |
| 8-15 | 22 | 23 (and one draw) |
| 16 on | 4 | 13 |

The player before it won 15 of 21 in rounds 1 to 7, with boards that were about as
strong. The league does not show such a difference: there the new rules for places win
more of the fights in rounds 1 to 7 (994 to 829), and the two networks are even
(854 to 875). So it was probably luck, or something about the server's bots.

In the last rounds of both games it did not win, it gave away its strongest character:

- Shard of the Ice Queen turned an upgraded Gingerbread Knight (45/33) into an upgraded
  Bearded Vulture (24/12), just before the fight that ended the game. The evaluator
  thought that the new character keeps the +14/+14 from the Knight's own text.
- It sold an upgraded Hercules (59/57) and bought a plain Jormungand (29/27).

League games end after 17 rounds or so, and only 6% of the turns it practises are in
round 16 or later. These live games lasted 14 to 23 rounds.

### Two guards

`LearnedPolicy` now leaves out two kinds of moves, whatever the network says:

- transforming a character when that makes it weaker on average. The evaluator also
  counts correctly now what a character loses with its own text.
- selling the strongest character on the board, from round 8 on.

In 130 league games with and without them there was no difference (0.03 +/- 0.28 places),
as these mistakes are rare there. They would have prevented both live mistakes above.

### The third run: late starts

Another 91 rounds, for 15,024 games in total (and their late starts), about 150 minutes
on 2026-12-25. Compared in 400 games against the player from the second run, four seats
each. For the late boards both played the same moment, with the seats swapped the second
time.

| | Ahead of the second run |
|---|---|
| From late boards, to round 20 or so | 0.12 +/- 0.06 places |
| Whole games | -0.09 +/- 0.17 places |

It plays late rounds slightly better: in whole games it won 385 fights from round 16 on,
and lost 332. But it won fewer before that (5,242 to 5,397), and that evens out. In 130
games with `shop` and `royals` at the table, its place was 3.44 and that of the second run
3.18, no clear difference either (0.27 +/- 0.42).

So `trained.npz` is still the player from the second run. The new one is in
`data/trained-late.npz`, on the computer that trained it, and `data/training.npz` goes on
from it. `data/training-10656.npz` goes on from the second run.

A crash on the way showed a mistake in the engine: with Wand of Weirding, Knighthood
upgraded the same character twice. Now the second time does nothing, which is assumed and
not checked in recordings. A game that crashes is now left out, and five end the run.

### How the first one won

Its boards have no more attack and health than those of the others (172 in round 10,
against 181 for `shop` and 162 for `royals`), but they work together better: Ranged
characters behind Support (Boom Hilda, Sporko, Baba Yaga, The Green Knight), Robin Wood,
and Shadow Assassin, which grows with every Slay. It rolls and casts more. Nobody told it
about these combinations.

A player that learns in an engine may also learn the engine's mistakes. So
this is how often recorded fights with its favourites come out exactly the same in ours.
For all fights from round 9 on, when most of them turn up, that is 85%.

| Card | Fights | The same |
|---|---|---|
| Shadow Assassin | 203 | 94% |
| Sword of Fire and Ice | 23 | 87% |
| Sporko | 103 | 85% |
| Boom Hilda | 68 | 84% |
| Baba Yaga | 90 | 83% |
| Robin Wood | 76 | 82% |
| The Green Knight | 49 | 80% |
| Mimic | 31 | 77% |
| Evil Eye | 55 | 75% |

Most are about as good as other late fights. Evil Eye and Mimic, which double other
cards, are a little worse and the first to look at.

## On the server

    python -m brawlin play --strategy trained

Its first three Practice games, on 2026-12-25, ended in places 5, 2 and 1. It won 32 of 45
fights (71%). In 13 games before that our other bots, in several versions, finished 6.5th
on average, never better than 3rd, and won about a quarter of their fights. Three games
are few, but a difference this large would be rare by chance (about 1 in 100).

It lost the first game with (1) four characters stuck in the hand for the last five rounds
and (2) Court Wizards, who are Ranged, in the front row. In the second it fought round 12 with
two empty places on the board.

Since then [the rules for places](positions.md) are new, which is about the second of these.

Before those games it had played against the simulated server in the tests. On 63,125
states that the real server sent in recorded games and bot logs, it always had a legal
move, within 10 ms.

- The hero is picked at random: in training it was always dealt one.
- A turn ends after 40 moves, as for the other bots. In the league 6 of 4,349 turns were
  longer, all with about 1,000 gold or more (from the Holy Grail) to roll with.
- Without numpy or its network it stops before logging in.

## Limits

- It learns to beat the players at its table. That is not the same as beating people or
  the server's Practice bots, so a live game stays the real test.
- Heroes and cards the engine does not know are not learned ([game.md](game.md)).
- Where cards stand follows [fixed rules](positions.md).
