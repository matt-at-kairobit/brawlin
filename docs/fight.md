# The fight engine

[`fight.py`](../brawlin/fight.py) plays fights in memory, about 650 a second on one
processor core. [`game.py`](../brawlin/game.py) uses it for [whole games](game.md).

```python
cards = Cards(catalog)  # once, for any number of fights
result = Fight(cards, ours, theirs, random.Random(1)).run()
result.winner, result.damage  # 0, 1 or None for a draw; what the loser takes
```

What each card does is in [`abilities.py`](../brawlin/abilities.py). Constant bonuses and
Support come from the card's text, as in [the board score](evaluation.md).

## How well it matches the real game

[`replay.py`](../brawlin/replay.py) plays a recorded fight again with the choices chance
made in it: who began, who was hit, what was summoned. Before every attack both boards
must have the same characters in the same places with the same attack and health, and in
the end the same winner and damage.

| 1,413 recorded fights | |
|---|---|
| Fights with only cards the engine knows | 1,168 |
| of those, the same from beginning to end | 1,095 (94%) |
| Attacks before the first difference | 95% |

Left to chance, 200 times per fight and with nothing taken from the recording but the
boards, it also predicts who wins (measured earlier on 1,541 fights, unknown cards
included):

| | Engine | Total attack and health |
|---|---|---|
| Names the winner (from round 2, no draws) | 91% | 69% |
| Log loss (lower is better) | 0.24 (0.20 on the 1,413 above) | 0.58 |
| Average health lost per fight (really 2.33) | 2.25 | |

Its chances can be taken literally: of the fights it gave 70 to 80%, we won 72%. The
rules were worked out from these same recordings, so expect slightly less on new ones.

## Rules, as measured

**Who attacks**
- Either side begins with equal chance, whatever the size of the boards. Hermes'
  Sandals, Hermes' Magic Beans and Sad Dracula begin for certain.
- Sides take turns. The next attacker is the first one after the last attacker's place,
  or whoever took that place since, and then from the left again. Without attack a
  character is passed over.
- Extra attacks (Lightning Dragon, Court Wizard) do not count as a turn.

**Who is hit**
- Anyone in the front row with equal chance, or in the back row once the front is empty.
  Flying characters go for the back row first.
- The one attacked hits back, unless the attacker is Ranged.

**Order of events**
- Before the first attack: characters and treasures with an effect at the start, then
  spells, then Lightning Dragon. The order among the first kind changes from game to game
  and we do not see why, so the engine leaves it to chance.
- In an attack: damage, those who survived it, deaths, Slay, Last Breath, Court Wizard.
  A character that dies while killing still gets its Slay.
- Losing a bonus because its giver died never kills, it leaves 1 health.

- Damage that Soltak Ancient prevents still counts as damage survived (Angry, Darkwood
  Creeper), also from Ring of Meteors: 9 of 9 recorded cases. A blow from a character
  with 0 attack does not: 0 of 10. The server shows both as 0 damage.
- Whether prevented damage sets off Cupid was never recorded. That it does not is a guess.

**Cards that need a word**
- **The Chupacabra** gives Monsters everywhere attack for good, and that includes those
  summoned in this fight and in later ones, copies too. What another character turns into
  gets none. The server does not show how much it is: `Side.monsters` has it. For
  recorded fights, `replay_game` counts it from our earlier fights of the same game; what
  an opponent has stays unknown.
- **Echowood** gains what any other character of its side gains in the fight, twice if
  upgraded: also constant bonuses, such as those that a summoned character finds on the
  board, and the health that Burn Beard makes of attack. Two of them feed each other, but
  what one copies is not copied again. It does not lose what others lose.
- **Cupid**: whoever survives its damage attacks its own side at once, as in any other
  attack, before other effects. If both die, the one that Cupid hit goes first.
- **The Round Table** sets everyone's bonus before it gives the first.
- **Shoulder Faeries** have the attack of the strongest Evil and the health of the
  healthiest Good character on their board as the fight starts, twice if upgraded. That
  does not change during the fight.

**New characters**
- They take the place of the dead one, else the next free one to the right, then to the
  left, then in the other row.
- Southern Siren and Phoenix Feather copy a character without the bonuses of the board it
  stood on. Juliet comes back with them. Mirror Mirror makes a plain 1/1.

**Mordred** brings a copy of the leftmost character of the hand, as it is there, when the
first of our characters dies. The original stays in the hand. The hand of an opponent is
never shown, so in a recording only our own Mordred can be right. **Mihri** gives Royals
+1/+2 for each Royal upgraded so far, those summoned in the fight too.

**The loser** takes the winner's level, plus 1 for each survivor, or 3 for an upgraded
one.

## What is missing

`unknown(side)` names cards that matter in a fight and that the engine ignores: Monster
Book, Deck of Many Things and The 9th Book of Merlin (random spells), Ambrosia and Captain
Croc.

Least certain among the others are The World Tree (13 of 22 fights the same), Phoenix
Feather (5 of 9), and Juliet and Friendly Spirit (about 3 in 4).

What a fight leaves for the rounds after is in `Fighter.gained` and `Side.spoils`. How
well that matches is in [game.md](game.md).
