# The compiled engine

    cargo build --release --manifest-path engine/Cargo.toml

[`engine/`](../engine/src) has the rules of [the fight engine](fight.md) and
[the shop engine](shop-engine.md) in Rust, for
[training on search](search-training.md), which needs far more games than Python can play.
It has no dependencies. [`fast.py`](../brawlin/fast.py) loads the library it builds,
and [`fast_shop.py`](../brawlin/fast_shop.py) has its shop:

```python
engine = Engine(catalog)  # once
end = engine.fight(ours, theirs, seed=1)  # who won, and all that the fight leaves behind
odds = engine.odds(ours, theirs, 500, seed=1)  # the same fight 500 times

shop = FastShop(engine, hero, seed=1)
shop.next_round()
shop.apply(3)  # a move by its number in shop.moves(), in the order of legal_moves
shop.brawl(other)  # both fight, and take over what that changed
```

Build it again after every change in `engine/`, or Python goes on with the old one. It is
built for the computer it is built on: Windows and Linux each need their own.

## It is the same as the Python engine

`fight.py` and `shop.py` stay the reference: a rule is worked out there, and then goes into
both. Both can
have the same luck, from the same generator and asked for the same choices in the same order.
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

This says that the two engines agree, not that they are right: against the real server the shop
is [98% the same](shop-engine.md).

`python -m unittest tests.test_fast tests.test_fast_shop` does a part of this in seconds. It is
skipped where the engine is not built.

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

What is missing for a search inside the engine is whole games, and the small network that picks
the moves.
