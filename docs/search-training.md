# A bot trained on its own search (BRAW-27)

The plan follows [the report on Slay the Spire](https://github.com/StS-Apotheosis/Apotheosis):
a transformer picks moves, a search in the engine finds better ones, and the network is
trained towards those. This page has the measurements so far and the design. Only the
benchmark is built.

## What it costs with the engine we have

    python scripts/bench.py data/cards.json

On Matt's Windows computer (12 threads, 10 workers, 2026-12-26, 20 games):

| | |
|---|---|
| A game of the trained player | 4.7 s of one core, 1,328 decisions |
| Options per decision | 24 |
| One line: an option, played on to the next round | 11 more moves, 25 ms in the engine |
| One search: every option in 4 worlds | **2.4 s** in the engine |
| A million searches | **68 hours** |

The report's first stage updates its network after 8,192 fights of 160 steps, which is 1.3
million searched decisions *per update*. With this engine that would take us almost four days
per update. A GPU does not help with that part.

A search also asks the network about 1,100 times what to do. The benchmark times a
transformer of the size below; it still has to run on the computer with the GPU.

## The engine has to be much faster

Three ways to get there, which add up:

1. **A compiled engine.** The rules are about 3,000 lines of Python. A game state becomes a
   small block of numbers that is cheap to copy. Moves are made without the server's
   commands, and what the network sees is written straight into its input.
2. **Fewer lines.** Options the network finds very unlikely are not searched, and only some
   decisions of a game are. The report searches every action; we have more of them.
3. **Many games at once**, so that the GPU gets thousands of states in one batch.

The aim is one line in 0.25 ms or less, a hundredth of now. That is a goal, not a measurement.

The Python engine stays as the reference. Both get the same state and the same choices of
chance and must end in the same place, over thousands of games, and the compiled engine must
repeat the recorded games as well as the Python one does.

## The design

| Part | First version |
|---|---|
| Network | Transformer, 8 layers, width 320, about 10M parameters (report: 14M) |
| Input | A token for each card, the hero, treasures, the player, and each option |
| Output | How good each option is, and the value of the position |
| Value | Final place, plus a bonus for first, as for the trained player |
| Search | Each option in K = 4 worlds, to the start of the next round, scored by the value |
| New policy | In proportion to policy x exp(beta x value), with beta to be tuned |
| Seats | 5 learn (4 to 6 to be compared), the rest are older versions, `trained`, `royals`, `shop` |
| Opponents in a search | Boards of the same round from recent league games |

The report's beta of 10 is for win probabilities and its own rewards. Ours have another scale.

[Looking ahead](ahead.md) is a warning: with the critic we have, one round ahead helped only
early fights. So the value network comes before the search, and has to beat the current
critic on games it has not seen, above all in rounds 8 to 14.

## Order of work

1. Run the benchmark on the computer with the GPU.
2. Build the compiled engine: fights first, then the shop, then whole games.
3. Train the value network on games of the trained player, and compare it with the critic.
4. Teach the transformer to copy the trained player, so that it does not start from nothing.
5. Train it on search in league games, then label harder states offline.
6. Compare it with `trained`, `royals` and `shop` in at least 300 league games.
