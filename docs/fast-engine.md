# The compiled engine

    cargo build --release --manifest-path engine/Cargo.toml

[`engine/`](../engine/src) has the rules of [the fight engine](fight.md),
[the shop engine](shop-engine.md) and [whole games](game.md) in Rust, for
[training on search](search-training.md), which needs far more games than Python can play.
It has no dependencies. [`fast.py`](../brawlin/fast.py) loads the library it builds,
[`fast_shop.py`](../brawlin/fast_shop.py) has its shop and
[`fast_game.py`](../brawlin/fast_game.py) its games:

```python
engine = Engine(catalog)  # once
end = engine.fight(ours, theirs, seed=1)  # who won, and all that the fight leaves behind
odds = engine.odds(ours, theirs, 500, seed=1)  # the same fight 500 times

shop = FastShop(engine, hero, seed=1)
shop.next_round()
shop.apply(3)  # a move by its number in shop.moves(), in the order of legal_moves
shop.brawl(other)  # both fight, and take over what that changed

game = FastGame(engine, seed=1)
while not game.over:
    for seat in game.waiting:  # everyone who has to move, in any order
        game.apply(seat, 0)  # a move by its number in game.shop(seat).moves()
print(game.standing)  # the winner first
```

Nobody in the shop sees what the others do, so all eight can be asked at once, and a GPU can
judge them together. The fights and the next round follow by themselves once all are ready.
`game.copy(seed)` goes on from any moment with other luck, for looking ahead. The same seed,
heroes and moves always give the same game, so `game.replay(moves)` plays one again.

[`fast_player.py`](../brawlin/fast_player.py) has the players that [learned](learning.md),
with their network, the points for strength, the guards and [the places](positions.md):

```python
mind = Mind(engine, shipped(TRAINED))  # one for any number of players and threads
turn = Turn(mind)  # one for each player
game.apply(seat, turn.choose(game.shop(seat)))
turn.think(game.shop(seat))  # all the options, with their chances
mind.finish(game)  # plays for everyone, to the end
```

[`fast_search.py`](../brawlin/fast_search.py) tries out what each option is worth, as
[looking ahead](ahead.md) does:

```python
search = Search(engine)  # one for any number of threads
values = search.values(turn, shop, worlds=[1, 2, 3, 4])  # a row for each option of think
ends = search.ends(turn, shop, worlds=[1, 2, 3, 4])  # the shops there, for another judge
if not turn.ending(shop):
    move = turn.take(shop, values.mean(axis=1).argmax())
```

All options get the same worlds: the same rival, the same luck in the fight, and the same new
cards as long as they use chance in the same way. `ends` has whole shops, with everything that
`shop.state()` tells, or a number for being knocked out.

Only Python reads the texts of the cards. What they mean goes to the engine as numbers, so a
new pattern in `evaluate.py` needs no change in Rust.

Build it again after every change in `engine/`, or Python goes on with the old one. It is
built for the computer it is built on: Windows and Linux each need their own.

## It is the same as the Python engine

`fight.py`, `shop.py` and `game.py` stay the reference: a rule is worked out there, and then
goes into both. Both can have the same luck, from the same generator and asked for the same
choices in the same order.
Then not only the winner has to be the same, but everything a fight leaves behind: attacks,
the number of choices, everyone's stats and bonuses, gold, quests and who died first.

| | Fights | Different |
|---|---|---|
| Recorded, with the choices that chance made there | 1,104 | 0 |
| On recorded boards, with other luck | 7,065 | 0 |
| On made-up boards, with every card we handle | 72,000 | 0 |
| On boards from league games | 900 | 0 |

The first row is every recording that the Python engine repeats to the end, of 1,413 fights in
the game's own recordings.

An upgraded 16/16 Papa Bear stops both engines, since no Mama Bear fits it. Nothing brings one
into a game.

In the shop, everything is compared after every move: the legal moves and their order, every
card with its stats, cost and marks, gold, all that is remembered for later rounds, and the
number of choices chance made.

| | Moves | Different |
|---|---|---|
| 32 whole games by `shop`, `royals` and `trained`, with 1,763 fights | 37,203 | 0 |
| Random moves from 2,242 recorded positions | 17,936 | 0 |
| Random moves on made-up tables, with every hero, treasure and spell | 143,183 | 0 |

The made-up tables have more upgrades, changed tribes and nearly finished quests than a game.
To see whether the comparison notices mistakes, 11 rules were broken on purpose, one at a time.
It found 10. The other needs The Holy Grail and Mimic together.

In whole games, the shop of whoever moves is compared before every decision. At the start of
every round and at the end, everyone's opponents, fights, last meetings, knockouts and places
are compared too. Ghosts are the boards of those who are out.

| | Games | Decisions | Fights | With a ghost | Different |
|---|---|---|---|---|---|
| By `shop`, `royals` and `trained` | 33 | 37,924 | 1,833 | 128 | 0 |
| By chance, with more buying than selling | 52 | 47,481 | 3,051 | 219 | 0 |

Six rules of the game were broken on purpose too, and all were found.

For the learned players, everything the network sees is compared at every decision, then the
chance of every option, and then the move:

| | Decisions | Different |
|---|---|---|
| In 23 whole games | 27,806 | 0 |
| From 4,544 recorded positions | 17,011 | 0 |
| On 3,068 made-up tables | 41,630 | 0 |

The chances differ by at most 0.00002, as numbers are added up in another order. Ten rules were
broken on purpose, and all were found.

A search is compared line by line: every option, in one world, for one round or two.

| | Lines | Different |
|---|---|---|
| From decisions in league games | 7,766 | 0 |
| From made-up tables | 5,612 | 0 |

The values differ by at most 0.0000004. For 2,585 of these lines the whole shop at the end was
compared too, and it was always the same. Three more searches, all from made-up tables, met the
impossible Papa Bear and stopped both engines. Of 11 rules broken on purpose, 10 were found.
The other was which treasure is taken when a turn takes more than 40 moves, which can no longer
happen: since then, lines have the [moves of a real turn](game.md#the-time-for-a-turn). With that
limit, 4,677 more lines and 27,946 moves of turns with 1,000 gold were compared: 0 different.

This says that the two engines agree, not that they are right: against the real server the shop
is [98% the same](shop-engine.md).

`python -m unittest tests.test_fast tests.test_fast_shop tests.test_fast_game
tests.test_fast_player tests.test_fast_search` does a part of this in a minute. It is skipped where the engine is not built.

## Speed

Fights a second on one core of Matt's Windows computer, on boards from league games:

| Rounds | Python | Rust | |
|---|---|---|---|
| 1-5 | 2,098 | 212,000 | 101 times |
| 6-10 | 702 | 56,000 | 80 times |
| 11-16 | 334 | 37,000 | 110 times |

Asked for one at a time from Python it is about 7,000 to 9,000, as handing over the boards
takes longer than the fight. So a search has to happen inside the engine as a whole.

The shop, with random moves over 14 rounds, the fights in between, and after every move the legal
moves and what every card shows:

| Python | Rust | |
|---|---|---|
| 1,353 moves a second | 185,000 | 137 times |

Whole games with the moves that our bots made, without the time they think:

| Python | Rust | |
|---|---|---|
| 1.08 seconds a game | 168 games a second | 181 times |

With 6 threads it is 429 games a second and with 12 threads 563, on 10 cores.

Whole games with eight trained players, thinking included:

| | Games a second | Moves a second |
|---|---|---|
| Python | 0.24 | 300 |
| Rust, one core | 18.5 | 23,500 |
| Rust, 12 threads | 82 | 103,000 |

That is 78 times faster on one core. Most of the time now goes to what the player sees and
thinks, not to the rules.

Searches of every option (23 on average) in 4 worlds, judged by the critic we have:

| | Searches a second | One line | 1.3 million searches |
|---|---|---|---|
| Rust, one core | 28 | 0.39 ms | 13 hours |
| Rust, 6 threads | 82 | | 4.4 hours |
| Rust, 12 threads | 103 | | 3.5 hours |

Python takes 2.4 seconds for one such search, so this is about 70 times faster on one core.
Separate processes are no faster than threads. This laptop has 2 fast cores and 8 slow ones, so
the Linux computer may well gain more from its threads. That has not been measured.
