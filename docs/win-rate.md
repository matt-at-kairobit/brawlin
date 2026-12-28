# Measuring how well the bot plays

```powershell
python -m brawlin play --games 20 --label "after BRAW-18"
python -m brawlin stats
```

The first command plays Practice games unattended, the second compares versions by the
logs in `logs/`. It needs no connection and can be run at any time.

## Playing many games

[`harness.py`](../brawlin/harness.py) keeps to the operator's terms
([login.md](login.md#permission-and-limits)):

- One game at a time, with a minute between games and three seconds between moves
  (unless `--pace` says otherwise).
- At most 30 games in one run, about five hours. A next run is up to a person.
- A lost connection or stuck game costs that game. Two in a row end the run.
- Anything else ends it at once: a failed login, a server that turns the bot away, a
  person in the game, or a bug. Logins are never retried.

Ctrl+C leaves the current game and stops. The computer must stay awake.

## Versions

Every log starts with the strategy (`shop`, `royals`, `trained`, `ahead`, `player` or `random`) and a
fingerprint of the files
that decide moves, including the weights. Changing one of them starts a new version in
the statistics, even if only a comment changed. `--label` adds a name for people. The
four games from before this are shown as `unknown`.

## Statistics

[`stats.py`](../brawlin/stats.py) shows for each version:

- **Placement**, the main measure, with its margin of error (95%) from 5 games up.
- **Won** (1st place) and **top 4**, with the range the true rate is likely in.
- **Fights** won, and **strength** of the board at the end of some rounds, with the number
  of games that got that far. Later rounds only count the games that lasted, so they look
  better than they are.
- Games that were not finished. They have no placement, so look at them before trusting
  the rest: a bot that gets stuck when losing would seem to play well.

Each version is then compared with the one before it, of the same strategy. "More than chance" means that
dealing the same placements out at random gives such a difference less than 5% of the
time. Comparing many versions, or looking after every game and stopping when it looks
good, will still produce false alarms.

## How many games it takes

Our player's placements vary by about 2.2 places from game to game. If the bot's do too,
this many games of each version give an 80% chance of noticing a difference:

| Difference in average placement | Games of each version |
|---|---|
| 2 places | 19 |
| 1.5 places | 34 |
| 1 place | 76 |
| 0.5 places | 304 |

A game takes 2 to 10 minutes, longer when the bot does well. So 20 games is an evening,
and only shows big improvements. Strength in rounds 4 to 8 may show smaller ones sooner,
but is only worth something as far as it leads to better placements.
