# Where characters stand

[`positions.py`](../brawlin/positions.py) decides who stands where before a fight, for
every bot except `random`. The rules are our own player's. Slots are counted from 0 here,
as in the code: 0 to 3 are the front row, 4 to 6 the back row. (The game's players
count from 1.)

## Who gets the back row

There are three places, given out in this order:

1. **Support** that has someone to help, the most helpful first. One that only helps
   Dwarves has no claim without Dwarves.
2. **Darkwood Creeper**, which only works while it lives.
3. **Ranged**, the strongest first. Cupid is Ranged, but also flies and goes in front.
4. **Slay**, one of them, if there is still room. The one that attacks first in the front
   row stays there.

Each Support stands behind the characters it helps most. The others are ordered so
that Slay and then Ranged attack first.

## The front row, from the first attacker on

1. **Flying** (the dragons and Cupid), who attack the back row
2. **Ranged** without room behind
3. **Slay**
4. everyone else, the highest attack first

Within each group the highest attack is first too. Attack that comes from a Support does
not count, as it changes with the place. Equals stay where they are, because every move
costs time in a live game.

## Does it help?

League games between the same player with the old and the new rules, four seats each:

| | Games | Places better |
|---|---|---|
| `trained` | 100 | 0.51 +/- 0.28 |
| `shop` | 100 | 0.68 +/- 0.37 |

The old rules only moved Ranged and Support to the back row and left the front as it was.

## Limits

- Treasures and heroes that care about places are ignored, such as Magic Sword +100 and
  Sting (first character), The Singing Sword (front row) and Horn of Olympus.
- It does not look at the next opponent.
- A network that learned from fights does better, but is not in use yet: see [placing.md](placing.md).
