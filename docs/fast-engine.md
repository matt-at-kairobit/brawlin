# The compiled engine

    cargo build --release --manifest-path engine/Cargo.toml

[`engine/`](../engine/src) has the rules of [the fight engine](fight.md) in Rust, for
[training on search](search-training.md), which needs far more fights than Python can play.
It has no dependencies. [`fast.py`](../brawlin/fast.py) loads the library it builds:

```python
engine = Engine(catalog)  # once
end = engine.fight(ours, theirs, seed=1)  # who won, and all that the fight leaves behind
odds = engine.odds(ours, theirs, 500, seed=1)  # the same fight 500 times
```

Build it again after every change in `engine/`, or Python goes on with the old one. It is
built for the computer it is built on: Windows and Linux each need their own.

## It is the same as the Python engine

`fight.py` stays the reference: a rule is worked out there, and then goes into both. Both can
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

`python -m unittest tests.test_fast` does a part of this in seconds. It is skipped where the
engine is not built.

## Speed

Fights a second on one core of Matt's Windows computer, on boards from league games:

| Rounds | Python | Rust | |
|---|---|---|---|
| 1-5 | 2,098 | 212,000 | 101 times |
| 6-10 | 702 | 56,000 | 80 times |
| 11-16 | 334 | 37,000 | 110 times |

Asked for one at a time from Python it is about 7,000 to 9,000, as handing over the boards
takes longer than the fight. So a search has to happen inside the engine as a whole.

Fights are only a small part of a search. Most of its time goes to the shop, which comes next.
