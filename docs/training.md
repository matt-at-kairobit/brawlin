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

### How it wins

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

## Limits

- It learns to beat the players at its table. That is not the same as beating people or
  the server's Practice bots, so a live game stays the real test.
- Heroes and cards the engine does not know are not learned ([game.md](game.md)).
- Where cards stand still follows the rules of the shop policy.
