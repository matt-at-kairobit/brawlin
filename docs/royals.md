# Forcing a Royals build

[`royals.py`](../brawlin/royals.py) is a second strategy, next to
[the shop policy](shop.md). It plays for one build when the cards allow it:

    python -m brawlin play --strategy royals --games 3

The aim is to be very strong around rounds 10 to 14, which takes cards that work together
and not just the best ones on offer. Losing some early rounds is fine, but we have to
live that long.

## The build

- **King Arthur** (level 4) gives our upgraded Royals +2/+2 for good at the start of each
  fight, +4/+4 when he is upgraded. Several of him add up.
- **Upgraded Royals** are what he feeds, so pairs and triples of Royals matter most.
- **Court Wizard** (level 4, Ranged) makes an extra attack whenever a Royal of ours is
  attacked and killed. Attack is worth more on it than on anyone else.
- **Sky Castle** upgrades a Royal from two copies instead of three.

Our player's recordings have 17 games with four or more Royals on average from round 10
on. They won 11 of them, and 47 of the other 78. That is too few to say Royals are better.

## When it goes for the build

At first it plays like the shop policy, leaning towards Royals only a little (0.5, enough
to decide between similar cards) and towards King Arthur (2). It goes for the build while
it owns **King Arthur, Sky Castle or two upgraded Royals**, and from **round 9** in any
case. From then on:

| | |
|---|---|
| A Royal or Court Wizard | Counts 1.6 times its stats when comparing characters |
| Buying | Extra value for King Arthur (5), Court Wizard (4), Fairy Godmother (1), a pair (1) or triple (2) of Royals, and any Royal early on (3, falling to 0 in round 14) |
| Rolling | 0.5 more than usual. In their Royals games our player rolls for 65% of their gold decisions after this point, and the bot for about 71% |
| Falling behind | Ignored until health is 15 or less. Before that it reacts like the shop policy, whenever its board is weaker than usual |

These hold from the start:

| | |
|---|---|
| King Arthur | Counts as the growth he still has to give until round 14, half of it, for each upgraded Royal |
| Darkwood Creeper, Riverwish Mermaid, Lancelot, Ivory Owl | Count 30% of the growth they still have to give, by the table below |
| Court Wizard | Gets 0.7 points for each attack and each Royal, up to four Royals |
| Selling | King Arthur last, then upgraded Royals, then Court Wizards |
| Treasures | Sky Castle first, and never replaced. Sword of Fire and Ice and Tell Tale Quiver count more with a Court Wizard |
| Transform spells | Never on a Royal |

The 0.7 comes from the recorded fights. From round 7 on, boards with four Royals and a
Court Wizard won 81% of 105 fights, where their stats alone predicted 64%. Four Royals
without one won as often as predicted.

## Cards that make the board grow

Most growth in our player's wins does not come from the shop. We compared the board before
and after about 1,300 recorded fights, by the cards on it:

| Card | Points gained for good in each fight |
|---|---|
| King Arthur | 21 (17 to 25) |
| Riverwish Mermaid | 11 (6 to 16) |
| Lancelot | 9.5 (4 to 15) |
| Darkwood Creeper | 5.2 (3 to 8) |
| Ivory Owl | 28 by its text; 32 measured in only 15 fights |

Counting all of it makes the bot buy these cards far more often than our player does (65%
the same choice when one is on offer, against 72% without it). At 30% it makes the same
choices as often as before.

## Three games to learn from

On 25 December 2026 our player forced Royals in three Practice games and won all three,
although good Royals came late each time.

| | First game | Second game | Third game |
|---|---|---|---|
| Hero | Potion Master | The Fates | The Fates |
| First King Arthur | round 7 | round 10 | round 10 |
| Royals on the board in round 5 | 1 | 2 | 2 |
| Cinder-Ella upgraded by her quest | round 7 | round 10 | round 9 |
| First Court Wizard | round 16 | round 9 | round 10 |
| King Arthur upgraded | round 15 | round 14 | round 11 |
| Lowest health | 15 | 3 | 24 |
| Growth from King Arthur | +94/+94 | +66/+66 | +98/+98 |

In the first two, few Royals came before King Arthur, others filled the gaps and were sold, and
round 11 was lost before the board took off around round 14. In the
first, Darkwood Creeper with Ring of Meteors added about as much attack as he did.

In the third, Sky Castle came in round 10. Our player then sold an upgraded Happy Little
Tree (8/35) and two others to fit in King Arthur and a Court Wizard. The board fell from
137 points to 114, and still won every fight from there on.

The round 9 deadline is for those late starts. In 110 simulated games, deadlines from
round 7 to 11 made no clear difference, so it follows how our player plays.

Heroes are still picked at random.

## Live games

The first version forced Royals from round 1. Three Practice games on 24 December 2026
ended 8th, 7th and 8th, in rounds 8, 11 and 9. King Arthur was offered once in all three,
and small Royals lost most fights in rounds 5 to 8. That is why it now waits for a reason.
This version has not been played live.

## Offline comparison

We simulated whole games: real shop odds, with opponents' strength, chances of winning
and damage taken from the recordings, and growth as in the table above. The same 200 games
for each, none of them used for choosing the numbers. This was before the deadline:

| | Shop policy | Royals, growth not counted | Royals |
|---|---|---|---|
| Royals on the board, round 12 | 1.1 | 3.0 | 3.3 |
| Upgraded Royals, round 12 | 0.4 | 1.3 | 1.4 |
| Games going for the build, round 12 | - | 73% | 79% |
| Average chance to win a fight, rounds 5 to 8 | 21% | 22% | 23% |
| Average chance to win a fight, rounds 10 to 14 | 46% | 47% | 50% |
| Last round reached | 10.0 | 10.0 | 10.4 |

Counting growth helps: 3.4 points in rounds 10 to 14, give or take 2.2, and 0.38 rounds,
give or take 0.26. Against the shop policy it is 4.1 points, give or take 3.1. That is
partly built in, since the simulation grows boards by the same measurements.

The middle rounds are still the weak spot. The simulation leaves out most abilities (Slay,
Support, quests), positions and heroes, and counts the Court Wizard's attacks only through
the 0.7 above. Only real games can settle it: see [win-rate.md](win-rate.md).
