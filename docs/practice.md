# Against the Practice bots, offline

    python -m brawlin practice trained --games 1000
    python -m brawlin practice player --player data/player.pt --placer data/placer.pt --games 200

How well would a player do in Practice mode? The league and `duel` only compare our own players
with each other. This plays whole games against what real Practice bots had, without the server.

## How it works

Nobody knows how the bots shop, but 93 recorded Practice games (74 of our own play, 19 of our bots)
show their boards. `brawlin/practice.json.gz` keeps them, with only cards, stats and places.

- Our player shops in the compiled engine as always, with a hero by chance.
- In every round it fights a board that some Practice bot really had in that round.
- When the bots go out is copied from one of the 37 recorded games that got down to the last bot. Who
  is knocked out while three of them are left is fourth.
- The last bot fights with the boards that the last bot of that game really had, and needs to be
  beaten as often as it was there.

After more recordings: `python -m brawlin practice --learn-from FOLDER` reads them and `logs/` again.

## Can it be trusted?

Checked against the games that were really played on the server:

- **Fights.** Every recorded fight was fought 200 times in the engine. In our bot's 19 fights from
  round 15 on it says 40% lost, and 42% were. In 130 of our own it says 9%, and 6% were.
- **Boards.** Those of `trained` have the same size as in its six live games, round by round, up to
  round 15.
- **Places.** `trained` came 2.2 on average in six live games (5, 2, 1, 2, 1, 2), and 1.87 here. But
  it won two of the six, and wins 80% here, so the end is probably too easy: two of the live games
  went on for 20 rounds and more against a bot whose board kept growing, and most recorded games are
  ones that we won sooner.

So use it to compare players, and expect a little less in real games.

## Results

| | Average place | Won | Top 4 |
|---|---|---|---|
| Copy of our play (`imitation.npz`), 1,000 games | 4.83 ± 0.16 | 18% | 41% |
| `trained`, 2,000 games | 1.87 ± 0.09 | 80% | 87% |
| `trained`, games 1,000 to 1,399 | 2.00 ± 0.21 | 76% | 86% |
| Large player with placer (`player-placed.pt`, about 11 hours or more), the same 400 | 1.13 ± 0.07 | 96% | 98% |

`trained` loses 43% of its fights in rounds 1 to 3 and 46% in rounds 4 to 7, then 23%, 10% and 5%.
When it does badly, it is because it is out before round 12.
