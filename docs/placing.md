# Learning where characters stand

The [fixed rules](positions.md) know nothing about Good Boy, Magic Sword +100 or Horn of Olympus. A
small network can learn that from fights. **No bot and no training uses it yet**, and the scripts
that made the numbers here are not in the repository.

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

On a board with Good Boy, it puts Good Boy first with Merlin and Trophy Hunter, with and without
Magic Sword +100. Nobody told it to.

## Limits

- It learned from boards of the `trained` player. Those of the large player are stronger and may
  need boards of their own.
- Every move costs time in a live game, and moves count towards the limit of a turn. The network
  does not know that yet, and moves more characters than the rules do.
