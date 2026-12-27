# Looking ahead

    python -m brawlin league ahead trained
    python -m brawlin play --strategy ahead

`ahead` ([`ahead.py`](../brawlin/ahead.py)) is the [trained player](training.md), but where
its network hesitates it tries its best ideas in the engine first. Nothing new was trained.

## How it chooses

1. The network says how likely each option is. If only one is at least 8% likely, that is
   the move. Otherwise the favourite and up to two others are tried.
2. A try plays the option, lets the plain trained player finish the turn, and fights a
   board that some league player had in that round. Then the critic from training says how
   good the start of the next round looks.
3. Each option gets 16 tries, with the same luck for all as far as possible.
4. Another option replaces the favourite only if it is better on average by more than one
   standard error.

`rivals.json.gz` has the boards, up to 60 for each round, from 100 league games.
`judge.npz` is the critic of the 10,656-game player.

If the engine cannot finish a try, as with a card it does not know, the favourite is
played and the log gets a warning.

## Does it help?

Four seats each against `trained`. Positive is better for looking ahead, with 95% margins.

| Tries | Rounds | Games | Places ahead | Processor time per game |
|---|---|---|---|---|
| 8 | 1 | 54 | 0.37 +/- 0.46 | 225 s |
| 8 | 2 | 54 | 0.27 +/- 0.50 | 508 s |
| **16** | **1** | **110** | **0.31 +/- 0.31** | 430 s |

**With the [compiled engine](fast-engine.md)** the last setting played 400 new games in six
minutes: 0.48 +/- 0.17 places ahead. So it does help. The four seats with it won 63% of the
games, where 50% is even. It is the same rule, but there the rivals are the same for every
option, and it goes on from the shop as it is, not from what the server shows of it.

Searching all options that are at least 1% likely, and choosing by log(chance) + beta x value,
is no clear improvement on that with this critic (120 to 150 games each):

| Worlds | Beta | Places ahead |
|---|---|---|
| 4 | 2 | 0.10 +/- 0.28 |
| 4 | 6 | 0.14 +/- 0.30 |
| 4 | 20 | 0.33 +/- 0.30 |
| 16 | 6 | 0.10 +/- 0.30 |
| 16 | 20 | 0.56 +/- 0.33 |

What follows is about the 110 games in Python, which were not used to choose the settings.
Their two halves gave 0.53 +/- 0.41 and 0.09 +/- 0.46, so they did not settle it.

Fights between the two, in those 110 games:

| Rounds | Won | Lost |
|---|---|---|
| 1-7 | 848 | 705 |
| 8-15 | 684 | 711 |
| 16+ | 94 | 97 |

The whole gain is in early fights. It is no stronger in the middle or late game, and it won
13% of its seats, where 12.5% is even. That fits how it works: it sees one fight ahead, and
leaves everything later to the critic. It looked ahead about 63 times per game and changed
14 of those moves.

## On what the server sends

On 931 states from 22 recorded games it always had a legal move, and the engine finished
every try. It looked ahead in 382 of them, for 2.0 seconds as a median, 7.3 at the 95th
percentile and 9.9 at most, with three games at once on this computer. It has played only
against the simulated server, never live. The bot looks after the connection while it thinks.

So `trained` stays the learned player to use, and `ahead` is there to try.
