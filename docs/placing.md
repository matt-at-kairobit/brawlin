# Learning where characters stand

The [fixed rules](positions.md) know nothing about Good Boy, Magic Sword +100 or Horn of Olympus. A
small network can learn that from fights, and then place the characters of the
[large player](player.md) in games, duels and training. **No live bot uses it yet.**

    python -m brawlin place --side player --player data/player.pt --hours 1 --device cuda:0
    python -m brawlin duel player champion --placer data/placer.pt
    python -m brawlin player improve --placer data/placer.pt --champion data/champion.pt

`--side trained` learns from the boards of the small player, and needs no large one. The network
is kept in `data/placer.pt`, which is not in git, and the same command goes on with it.

## The teacher

[`placing.py`](../brawlin/placing.py) lets the same characters fight in many arrangements, all
against the same boards of the same round and with the same luck. An arrangement is worth the share
of fights won minus the share lost. `search` tries about 130 of the up to 5,040 arrangements, first
with few fights and then the promising ones with more. That takes about a second for a board.

## The network

[`placing_net.py`](../brawlin/placing_net.py) (needs torch) reads the characters, the hero, the
treasures and the spells of the next fight, by who they are and not only by their numbers. It says
what each character would bring to each slot, and from that scores all arrangements at once. It has
0.8 million numbers. It does not see how the characters stand now, or the opponent.

It learned from 38,000 boards of the `trained` player with 80 arrangements each, by swaps from our
rules and by chance. Then it learned from as many again, where it had proposed 40 of the 80 itself.

[`placing_training.py`](../brawlin/placing_training.py) does both at once: some processes play and
fight, the network learns from what they find, and they go on with its newest version. Progress:
`explained` is how much of the differences between arrangements it knows on boards that it never
learns from, and `better than they stood` what its favourite there gains over how they stood.

## In games

At the end of a turn, the network is asked once and the engine moves everyone there. That fits in the
limit of moves, as the turn ends in time for it. In a [search](fast-engine.md) every line stops at the
end of the turn, is placed and then goes on to the fight. Many lines end with the same board, which
is asked about only once. In a duel `--placer` is for the player and `--champion-placer` for the
champion. In training both get the same one, so that only the shop makes a difference.

## Does it help?

Boards from new games, wins minus losses for each fight, compared with the fixed rules:

| | All 910 boards | 388 of them |
|---|---|---|
| The network after the first boards | +0.088 ± 0.009 | +0.086 ± 0.014 |
| After the second | | **+0.094 ± 0.015** |
| The search | | +0.105 ± 0.014 |

It is worse than the rules by more than 0.1 on 0.5% of the boards, and better by more on 36%.
The search is chosen and measured against the same opponents, so its number is a bit too good.

Whole games, four seats of `trained` with the network and four with the rules, each game played
twice with the seats swapped: **0.28 ± 0.14 places better** in 384 games, 56% of the wins.

The same with a small player of the large kind (6 minutes of training), by `duel player champion`
with one file for both and `--placer` for one: **0.42 ± 0.15 places better** in 400 games, 61% of
the wins.

On a board with Good Boy, it puts Good Boy first with Merlin and Trophy Hunter, with and without
Magic Sword +100. Nobody told it to.

## Limits

- It learned from boards of the `trained` player. Those of the large player are stronger and may
  need boards of their own.
- Every move costs time in a live game. The network does not know that, and moves more characters
  than the rules do.
- Without a GPU a search takes about three times as long with it. It was not measured on a GPU.
- `trained` and the search of the old bots still follow the rules.
