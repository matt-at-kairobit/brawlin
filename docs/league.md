# The self-play league

```powershell
python -m brawlin league shop royals random --games 200
python -m brawlin league shop shop:roll=2 "shop:cast free=0,triple=8"
python -m brawlin league
```

[`league.py`](../brawlin/league.py) lets bots play each other in memory
([game.md](game.md)) and ranks them. It never connects to a server. The first two
commands add games to `data/league.jsonl`, the last one only shows the ranking.

A bot is `shop`, `royals`, `learned` ([learning.md](learning.md)), `trained`
([training.md](training.md)) or `ahead` ([ahead.md](ahead.md)), which all need numpy, `random`
(any legal move, as a baseline), or `shop` and `royals` with other weights than those in [`habits.json`](../brawlin/habits.json).

With half of the processor cores (`--workers`) this gives about 100 games a minute on
a computer with 12. Ctrl+C keeps the games so far.

## Games

- All eight seats are bots from the list. Everyone gets as many seats as the others, and
  chance fills the rest. With more than eight bots, some sit out each game.
- Heroes, seats and everything else come from the number of the game, so the same bots
  play the same game again. A crash is recorded with its number, and five end the run.
- A bot's name has a fingerprint of its code and weights. After a change it counts as a
  new bot, ranked against the results its old version left behind.
- Changing the engine or the cards makes games impossible to compare, so the ranking
  only shows games by the current engine.

## Ranking

- **Rating**: 400 points more means finishing ahead ten times as often as behind, as in
  chess; the average is 1500. Unlike the average place, it does not depend on who else
  was at the table.
- **Place, won, top 4**: over all seats of a bot. An average player has 4.5, 12.5% and
  50%, but only against equals.
- **Over**: how many places a bot was ahead of the next one, in games with both. Seats in
  one game are not independent, so each game counts once.

Margins are 95%. Among many bots a few differences look clear by chance alone, so check
a winner in a new run before believing it.

## What it does not tell

The league shows who is best against these bots. The server's Practice bots and people
play differently, and some cards and heroes are missing from the engine. A better rating
is a reason to try a bot live, not proof that it does better there.
