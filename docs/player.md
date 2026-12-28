# The large player

A transformer that chooses the moves. It sees [every single thing](value.md#what-it-sees) on the
table, copies the [trained player](training.md) first, and then learns to choose at once what a
[search](fast-engine.md) finds after trying things out. Then the search starts from a better
player, and so on.

    python -m brawlin player copy --hours 1 --device cuda:0
    python -m brawlin player improve --hours 8 --device cuda:0 --actors cuda:0,cuda:1
    python -m brawlin duel player trained --device cuda:0

It needs numpy, torch, the [compiled engine](fast-engine.md) and `data/cards.json`, and starts from
the value network in `data/value.pt`. It plays its own games, offline. No bot uses it yet.

## The network

It is the [value network](value.md) with a token for each option: what is done (buy, sell, cast ...),
and exactly which card and which target it is about, also if there are two equal ones. The options
are those of the trained player: legal moves without the ones that come to the same. Where cards
stand and how a turn ends still follow the rules.

Options look at the table and at each other, but the table does not look at the options. So:

- A position is worth the same whatever may be done in it, as it should be.
- It starts with all that the value network knows. Before any training its values are exactly the
  same.
- One network does both: it chooses, and it judges where the search ends.

## Copying

The trained player plays for everyone, with one choice in ten left to chance. The network learns
the chances that it gives to each option, and how the games end.

## Improving

Eight seats in every game:

| Seats | Who | Why |
|---|---|---|
| 5 | The player, with a search for half of its decisions | These are what it learns from |
| 1 | The player without a search | Shows how good it is by itself |
| 2 | The trained player | The measure for both |

A search tries the likeliest options, six at most, and one of the others by chance, each in the
same 16 worlds. The turn is finished by the small network in the engine, a rival's board follows,
and the player judges the start of the next round. The new chance of an option is

    old chance x exp(50 x value)

and options that were not tried count as average. The player learns these chances, and how the games
end. The processes that play take over the newest player every five minutes.

The 50 was measured. For 346 decisions of the trained player, every option was tried in 64 worlds.
A few of them chose, and the others told how good that was (gain in reward, times 1,000):

| | 4 worlds | 8 worlds | 16 worlds |
|---|---|---|---|
| x 6 | 1.1 | 1.1 | 1.1 |
| x 15 | 3.0 | 3.4 | 3.1 |
| x 50 | 5.6 | 6.2 | 7.3 |
| x 200 | 5.3 | 7.8 | 8.4 |

The margins are about 3. Four worlds looked good enough, for the least work. They were, until the
player had learned for an hour: see [below](#is-the-search-still-better-than-the-player). Now there
are 16.

## Reading the progress

| | |
|---|---|
| `agrees` | Copying: how often it would choose the same, in games it never learns from |
| `explained` | Copying: how well it knows how a game ends, as for the value network |
| `surprise, choices` | How far its chances are from those to learn; 0 is the same |
| `changed by search` | Improving: how often the search chose something else. It should go down |
| `searcher ahead of trained` | Improving: places better in the same games, and the margin |
| `player ahead of trained` | The same without a search: this is what has to go up |
| `waiting for games` | The share of the time that the learning had nothing to do |

Everything is saved in `data/player.pt` with each line. The same command goes on from there until
`--hours` have been trained in that stage.

## Is the search still better than the player?

    python -m brawlin duel searcher player --games 200 --device cuda:0 --tries 16 --beta 50

`--tries` is the number of worlds for each option and `--beta` how much a better value counts.
`player improve` takes both too, also when it goes on with a player.

In the first long run, with 4 worlds, the seats with a search fell behind the one without after an
hour (1.26 against 1.75 places ahead of `trained`), and the player stopped getting better at about
1.6. So the search played against the player of that time, 200 games each:

| Worlds | Beta | Search ahead of the player |
|---|---|---|
| 4 | 50 | -0.54 ± 0.19 |
| 4 | 15 | -0.13 ± 0.21 |
| 16 | 50 | **+0.20 ± 0.19** |

With 4 worlds, luck decided too often. The player averages that out over many decisions, which is
how it got past its own search. If it stops again with 16, the next suspect is the small network:
it finishes the turns, and may not know how to go on from what the player does.

## Does it learn its games by heart?

    python -m brawlin judge data/player.pt data/player-copy.pt data/value.pt --device cuda:0,cuda:1

Every game that it learns from gives hundreds of decisions with the same end, and each is used
three times. So `surprise, places` in the training can fall because the network remembers the
games. Then it judges new positions worse, and with them the search.

The first file plays new games, with the seats and the search of the training. Then all files say
how these will end:

- `surprise, places` is the number of the training, but for games that are new. If it is much
  higher here, the network remembers.
- `against the first` compares the others with the first one in the same games. If an older network
  is less surprised, training has made the judge worse.
- `only the round` knows how often each place follows in each round of these games, and nothing else.

## Looking at its boards

    python -m brawlin boards player --games 200 --device cuda:0

It plays games and tells what the winners' boards have in common at the end: characters,
treasures, the largest tribe. It shows some in full (`--show`), with `*` for upgraded characters.
`--player data/player-copy.pt` looks at another file, `--against trained` gives four of the seats
to someone else, and then the wins are counted too.

## First try

A small network (3 layers of width 96) on the Windows computer without a GPU, only to see that
everything works:

| | Places ahead | Games |
|---|---|---|
| After 9 minutes of copying, against `trained` (agrees 69%, from 4%) | -0.77 ± 0.35 | 80 |
| The same player with its search, against itself without | **+0.82 ± 0.25** | 160 |
| After 15 more minutes of improving, against `trained` | -0.57 ± 0.34 | 80 |

So the search finds better moves than the player, which is what it learns from. That improving
works is not shown yet: the last step is within chance, and it was only 422 steps of 256 decisions,
less than the warm-up.

## Not there yet

- The search finishes its turns with the small network, not with the large one, which would be
  much slower.
- Opponents are only itself and the trained player. The other bots exist only in Python.
