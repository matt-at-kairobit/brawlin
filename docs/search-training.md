# A bot trained on its own search (BRAW-27)

The plan follows [the report on Slay the Spire](https://github.com/StS-Apotheosis/Apotheosis):
a transformer picks moves, a search in the engine finds better ones, and the network is
trained towards those. This page has the measurements so far and the design. The
benchmark, the compiled engine and the training of the value network are built.

## What it costs with the engine we have

    python scripts/bench.py data/cards.json

Measured on 2026-12-26 with the trained player, on the two computers we have:

| | Windows, 10 workers | Linux, 22 workers |
|---|---|---|
| Processor threads | 12 | 24 |
| A game | 4.7 s of one core | 4.1 s of one core |
| Options per decision | 24 | 24 |
| One line: an option, played on to the next round | 25 ms in the engine | 22 ms |
| One search: every option in 4 worlds | **2.4 s** in the engine | **2.0 s** |
| A million searches | **68 hours** | **26 hours** |

The report's first stage updates its network after 8,192 fights of 160 steps, which is 1.3
million searched decisions *per update*. With this engine that would take the Linux computer
33 hours per update. A GPU does not help with that part.

## What the GPUs can do

The Linux computer has two RTX 3060 cards with 12 GB each. One of them, with a transformer of
9.9M parameters and 48 tokens (PyTorch 2.16, untuned; positions at the start of a round turned
out to have about 15, so it should be faster):

| Batch | States a second to play | When learning |
|---|---|---|
| 256 | 10,602 | 3,168 |
| 1,024 | 10,560 | 2,569 |
| 4,096 | does not fit | |

A search with 24 options in 4 worlds plays 96 lines of about 10 moves. For 1.3 million
searches, with both cards sharing the work evenly (about 21,000 states a second, not tried):

| Who plays the moves inside a search | States for the transformer | Time per update |
|---|---|---|
| The transformer | 1.2 billion | about 16 hours |
| The small network, the transformer judges the ends | 125 million | under 2 hours |

So the small network plays the lines, inside the compiled engine, and the transformer only
judges where they end. Updates will also have to be smaller than the report's.

## The engine has to be much faster

Three ways to get there, which add up:

1. **A compiled engine.** The rules are about 3,000 lines of Python. A game state becomes a
   small block of numbers that is cheap to copy. Moves are made without the server's
   commands, and what the network sees is written straight into its input.
2. **Fewer lines.** Options the network finds very unlikely are not searched, and only some
   decisions of a game are. The report searches every action; we have more of them.
3. **Many games at once**, so that the GPU gets thousands of states in one batch.

The aim was one line in 0.25 ms or less, a hundredth of the Python engine. It is 0.39 ms on one
core of the Windows computer: [the measurements](fast-engine.md#speed).

The Python engine stays as the reference. Both get the same state and the same choices of
chance and must end in the same place, over thousands of games, and the compiled engine must
repeat the recorded games as well as the Python one does.

## The design

| Part | First version |
|---|---|
| Network | Transformer, 8 layers, width 320, about 10M parameters (report: 14M) |
| Input | The whole state, nothing summed up: see below |
| Output | How good each option is, and the value of the position |
| Value | Final place, plus a bonus for first, as for the trained player |
| Search | Each option in K = 4 worlds, played by the small network to the start of the next round, scored by the value |
| New policy | In proportion to policy x exp(beta x value), with [beta 50](player.md#improving) |
| Seats | 5 learn (4 to 6 to be compared), the rest are `trained` and the player without a search |
| Opponents in a search | Boards of the same round from recent league games |

### Nothing about the state gets lost

The networks we have see a summary: 49 numbers about the whole table, and for each zone which
names are in it. A card's name, stats and slot are not tied together, so they cannot tell
which of two characters is the big one, or who stands behind whom. Upgraded and plain cards
have the same name there. The new networks, the value network included, get everything a player
can know, one token for each thing:

| Token | What it says |
|---|---|
| Each card on the board, in the hand and in the shop | Which card it is, plain or upgraded, zone, slot, attack, health, cost, tribes it has now, quest counter, bonuses only for this round |
| The hero | Which hero, with its counter |
| Each treasure | Which treasure, and its slot |
| Each treasure or hero on offer | Which one |
| The player | Round, moves left, gold, level, experience, health, lock, whether a spell was cast, and what is remembered for later rounds |
| Each option | What it does, and which of the tokens above it is about: the card and its target |

"Which card" is a learned vector of its own for each card, next to what its text means.
Equal cards stay separate tokens. A test shows it: from the tokens the state is rebuilt exactly,
for every position of recorded and league games. This is [built](value.md), also the tokens
for [options](player.md).

The search can hand over the full positions where its lines end (`Search.ends`), not only the
summary that the present critic gets.

The report's beta of 10 is for win probabilities and its own rewards. Ours have another scale.

[Looking ahead](ahead.md) shows that search helps, with the critic we have: about half a place.
But one round ahead helped only early fights when we looked at them. So the value network comes before the search, and has to beat the current
critic on games it has not seen, above all in rounds 8 to 14.

## Order of work

1. Run the benchmark on the computer with the GPUs. Done.
2. Build the [compiled engine](fast-engine.md): fights, the shop, whole games and the small
   network that plays the moves, and the search. Done.
3. Train the [value network](value.md) on games of the trained player, and compare it with the
   critic. Done: a search with it ends 0.7 places ahead of one with the critic.
4. Teach the transformer to copy the trained player, so that it does not start from nothing. [Built](player.md), as is the next step; both still have to run on the GPU.
5. Train it on search in league games, then label harder states offline.
6. Compare it with `trained`, `royals` and `shop` in at least 300 league games.
