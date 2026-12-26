# Learning from recorded games

```powershell
py -3.12 -m brawlin learn "$env:USERPROFILE\AppData\LocalLow\Good Luck Games\Storybook Brawl"
python -m brawlin league learned shop royals random
```

The first command teaches a small neural network to choose what our own player chose in
recorded games. It works offline and takes about two minutes. The result,
`brawlin/imitation.npz`, plays in [the league](league.md) as `learned`. It has never
played on a server, and `brawlin play` only offers the player that came out of
[training.md](training.md).

This network copies, it does not learn from winning or losing. It is the starting point
for [training.md](training.md), which does.

Learning and the `learned` player need numpy; the rest of the bot does not. Some builds of
numpy (`Build Dependencies: blas: auto` in `numpy.show_config()`) come without a fast
matrix library, and training then takes about ten times as long.

## What it decides

[`learned.py`](../brawlin/learned.py) turns the legal moves into **options**: buy a card
for the board, keep it in the hand, sell, cast on a target, play from the hand (over
whom, on a full board), roll, lock, end the turn, or take or skip an offered card. Where
exactly a card stands is still up to the rules of the shop policy, before the turn ends.

Each option gets a score from what is on the board, in the hand and in the shop, our
gold, health, level and round, and the cards in question with their stats, tribes and
the strength they add. Each card also has 12 numbers of its own, which are learned.

The player takes the best option of the likeliest kind. "Sell something" can be likely
while no single sale is. In a trial league of 90 games that was better than the likeliest
option (place 4.4 against 5.5) or choosing by chance (6.3).

## How well it copies

Decisions with at least two options, in games left out of the training. An answer is only
right if it is the same move at the same moment, with the same card.

| 3,157 decisions in 23 games | Decisions | Learned | Rules | By chance |
|---|---|---|---|---|
| **All** | 3,157 | **51%** | 23% | 6% |
| Roll | 1,032 | 72% | 18% | 4% |
| Buy | 364 | 69% | 39% | 6% |
| Play from the hand | 339 | 17% | 29% | 4% |
| Sell | 331 | 8% | 3% | 4% |
| Keep in the hand | 311 | 42% | 12% | 4% |
| End the turn | 306 | 70% | 48% | 11% |
| Cast | 246 | 39% | 20% | 5% |
| Take an offered card | 143 | 57% | 26% | 19% |
| Lock | 69 | 7% | 25% | 14% |
| Skip an offer | 16 | 25% | 19% | 12% |

The network used for playing is trained on all 99 games, 15,378 decisions.

"Rules" is the shop policy on the same decisions. It does badly here mostly because it
does things in another order, such as playing its hand first; on spending decisions alone
it agrees much more often ([shop.md](shop.md#how-well-it-matches)). So this table shows
how well each one copies, not how well it plays.

Which character to sell, and which to play over which, is the weakest part.

## How well it plays

400 league games on 2026-12-25, two seats for each:

| | Rating | Place | Won | Top 4 |
|---|---|---|---|---|
| Royals | 1879 +/- 45 | 3.04 | 31% | 72% |
| Shop | 1859 +/- 42 | 3.21 | 11% | 81% |
| **Learned** | 1733 +/- 45 | 4.25 | 8% | 48% |
| Random | 529 +/- 127 | 7.50 | 0% | 0% |

So it plays far better than chance, and a place behind the shop policy (1.04 +/- 0.16).
In a trial league its boards were weaker from early on: about 143 in round 10, against
178 for the shop policy.

## Limits

- Our player's choices are copied from won and lost games alike.
- The two players that follow rules were partly built from the same recordings.
- It knows nothing of the opponents, and cards that never came up count as average ones.
