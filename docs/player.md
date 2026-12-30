# The large player

A transformer that chooses the moves. It sees [every single thing](value.md#what-it-sees) on the
table, copies the [trained player](training.md) first, and then learns to choose at once what a
[search](fast-engine.md) finds after trying things out. Then the search starts from a better
player, and so on.

    python -m brawlin player copy --hours 1 --device cuda:0
    python -m brawlin player improve --hours 8 --device cuda:0 --actors cuda:0,cuda:1
    python -m brawlin duel player trained --device cuda:0

It needs numpy, torch, the [compiled engine](fast-engine.md) and `data/cards.json`, and starts from
the value network in `data/value.pt`. It learns from its own games, offline.

## The network

It is the [value network](value.md) with a token for each option: what is done (buy, sell, cast ...),
and exactly which card and which target it is about, also if there are two equal ones. The options
are those of the trained player: legal moves without the ones that come to the same. Where cards
stand follows the rules, or [a network of its own](placing.md) with `--placer`.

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

and options that were not tried count as average. The player learns these chances, each three times.
How games end it learns [mostly from others](#how-games-end). The processes that play take over the newest player every five minutes.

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

## How games end

A game teaches only one thing about this for each player in it, however many decisions it has. In
the first long run, hundreds of decisions of the same few games said the same, three times each, and
the network learned the games by heart ([measured](#does-it-learn-its-games-by-heart)). So now:

- For every job of games with a search there are four of quick games without one: six players and two
  trained ones. Only how these end is learned. In half of them one choice in ten is left to chance,
  because a search also asks about positions that the player would avoid.
- Only 8 decisions of each player in a game know how it ended, and each is used once. (Copying keeps
  about 20, and learned nothing by heart.)
- One job in eight is kept out, quick or not. Those games say how well the player judges what is new
  to it. The choices of a search are still learned from them, but never how they ended.

## Mending the judge

    python -m brawlin player repair --hours 1 --device cuda:0 --actors cuda:0,cuda:1

For a player that has learned games by heart. It plays only quick games, and learns from 16
decisions of each player in them. How they end is new to the
network, and as choices it learns those that it made before the repair, so that it goes on playing
the same way. `player improve` goes on from there, with its hours counted from 0.

Tried small, without a GPU: a player (3 layers of width 96) learned 40 games again and again for four
minutes, and was then repaired for 12 minutes (477 steps of 128 decisions, with a faster rate and a
shorter warm-up than normal). `surprise, places` in 60 new games:

| | New games | Ahead of `trained`, 80 games |
|---|---|---|
| Before | 1.71 | |
| After learning by heart (0.57 in its own 40 games) | 3.06 | -1.51 ± 0.32 |
| Repaired | **1.74** | -1.20 ± 0.33 |

It chose the same as before the repair in 92% of the decisions.

## Reading the progress

| | |
|---|---|
| `agrees` | Copying: how often it would choose the same, in games it never learns from. Repairing: the same as before the repair |
| `explained` | In games it never learns from: how well it knows how a game ends, as for the value network |
| `surprise, choices` | How far its chances are from those to learn; 0 is the same |
| `surprise, places` | The same for how games end, in those it learns from |
| `surprise, new games` | Repairing and improving: the same in games kept out. **If this goes up, or stays far above the line before, it learns by heart** |
| `changed by search` | Improving: how often the search chose something else. It should go down |
| `searcher ahead of trained` | Improving: places better in the same games, and the margin |
| `player ahead of trained` | The same without a search, also from quick games: this has to go up |
| `searcher ahead of player` | Improving: what there is to learn from the search. Below 0, it harms |
| `places with themes`, `places with whole boards`, `places going for a build` | Improving with [themes](#games-with-themes): the average place of who got a part of a board, a whole one, or went for one |
| `... ahead of champion` | The same two against the [champion](#the-champion), if there is one. Those against `trained` are then gone |
| `waiting for games` | The share of the time that the learning had nothing to do |

Everything is saved in `data/player.pt` with each line. The same command goes on from there until
`--hours` have been trained in that stage.

## The champion

After the first long runs the player was more than two places ahead of `trained` and won about 88%
of the games. A better player can hardly show there. So another large player can be the measure:

    cp data/player-improved.pt data/champion.pt
    python -m brawlin player improve --hours 12 --out data/player-fixed.pt --champion data/champion.pt
    python -m brawlin duel player champion --player data/player-fixed.pt --champion data/champion.pt

The champion never learns. In training it takes the two seats of the trained player in every game, so
the player also learns against someone better. It can be added or changed when a run goes on, and
starts at 0: a copy of the player is level with it. `trained` still finishes the turns in a search,
unless there is [a finisher](#who-finishes-the-turns).
Each process that plays keeps one more network on its GPU.

## Games with themes

Some cards are worth little until there are several that go together, and then the player may never
find out. Measured with the player of 28 December (`player-placed.pt`), by putting
other characters on its boards from round 10 on, against the others of that round:

| On the board instead | Wins minus losses | What the network said |
|---|---|---|
| Nothing changed | -0.13 ± 0.05 | |
| Angry, Tweedle Dee, Greedy, Fanny, two Dubly and Amy | -0.91 ± 0.02 | much worse |
| The same with Lordy for Amy | **+0.04 ± 0.08** | just as bad as with Amy |
| The same with an upgraded Lordy | **+0.51 ± 0.07** | nearly as bad |

None of these 96 boards had a Lordy. With only two or three Dwarves a board gets no better, and the
network thinks less of it with each one, so its own search teaches it to leave them alone.

That is one fight. The player then went on with such a board to the end of 113 other games:

| On the board instead | Places gained | What the network said |
|---|---|---|
| The Dwarves with Amy | -1.37 ± 0.13 | -0.43 |
| The same with Lordy for Amy | -0.56 ± 0.13 | -0.44 |
| The same with an upgraded Lordy | -0.05 ± 0.14 | -0.40 |

So Lordy is worth 0.8 places and the network does not see it. But the board as a whole does not beat
what the player had, at least as it plays now: it has never learned to go on with Dwarves. Single
upgraded cards that win more fights than the network thinks (Echowood, Shoulder Faeries, Copycat,
Medusa) gained nothing that could be measured by the end either (138 games, each ± 0.12), while
Good Boy, which it likes, gained 0.51 ± 0.14. Whether more is to be had from them has to show in
the training.

    python -m brawlin player improve --themes 0.5 ...

In this share of the games, three seats of the player do something else. The others play as always.

**One gets a part of a board** ([themes.py](../brawlin/themes.py)), at the start of one of the
rounds 5 to 12:

- From one character to all are replaced by those of a theme, in half of the cases the weakest first.
  So there are finished boards and the way there.
- It is about as much as before: upgraded for upgraded, nothing above the player's level, and with
  what the one before had gained, up to 1 for each round.
- A card that the theme is about, like Lordy, is in the shop in 4 of 10 cases. So a search can find
  what it does.

**One gets a whole board** at the start of the first round at level 6, usually round 12 to 14. Before
that, nothing can have Lordy or Good Boy on it. Everyone who does not fit is replaced, by the same
rules as above, empty places are filled, and all cards that the theme is about are there.

**One goes for a build**, as [below](#going-for-one-build), from when a card that the build is about
turns up. After three rounds, or once it has four of the characters and one of those, it plays on as
it likes. The build is Dwarves, Treants, Echowood, scam, Faeries or Monsters: going for one of the
others costs places even then.

What nobody could know is not learned: decisions of a seat before it got a board, or before it was
free again, do not learn how the game ended. And a choice that someone was made to take is not learned
at all, so the player does not copy it. It only learns what the position is worth that came of it.

**Spells** are a theme with treasures: Merlin's Hat, Crystal Ball or both, with Spell Weaver, Wizard's
Familiar and others who profit from spells. A part of it comes in round 4 to 6, from level 3 on, as
they need time to grow. Peter Pants never gets past level 3 and has little else, so in these games
every player with this hero gets them.

With `trained` on all seats, a whole board gained between -0.7 (Royals) and +1.2 places (Treants), 130
games each, ± 0.3. Spells gained 0.9. So a gift is about worth what it replaces, or somewhat more.

The other themes are Dwarves with Lordy; Echowood with Good Boy and Friendly Spirit; "scam", which gets
around attack and health (Medusa, Cupid, Rotten Appletree, Doombreath, The Great Pumpkin); Treants;
Shoulder Faeries with something strong of Good and of Evil; Royals, Mages, Monsters and Animals; and
single cards that were misjudged. `weight` in the file says how often each comes.

The three lines about places in the progress say where those players ended on average, for each theme,
and how many there were. They should go down for the good ones as the player learns to use them. These
games do not count for who is ahead of whom.

## Going for one build

    python -m brawlin builds --games 200 --device cuda:0
    python -m brawlin builds dwarves treants --side trained

Does the player leave a build alone because it is weak, or because it never learned it? One seat of
each game goes for a build ([builds.py](../brawlin/builds.py)): options that bring a card of it get
likelier by exp(8), a card that the build is about by exp(12), and selling one gets less likely by as
much. The network decides the rest: when to roll and level, what to cast, which treasure to take. The
other seven play as always. The same game is played with nobody committed too, and `gained` is how
many places better that seat ended with the build.

There are two ways: from a round on (`--since`), whatever is offered, and only while a card that the
build is about, like Lordy, is in the shop or already owned. For the second, `did` is how often that
happened, and `gained then` counts only those games.

A build that does well here is good. One that does badly may only be played badly, as the network
never learned what to do with it.

Measured on 2026-12-29 with the themed player after 27 hours of training, 96 games for each build
and way (`--since 6`):

| build | gained, from round 6 | gained, key card seen | did | gained then |
| --- | --- | --- | --- | --- |
| scam | -0.20 +/- 0.30 | -0.08 +/- 0.13 | 34% | -0.24 +/- 0.36 |
| monsters | -1.69 +/- 0.43 | -0.10 +/- 0.18 | 50% | -0.21 +/- 0.37 |
| echowood | -0.27 +/- 0.31 | -0.11 +/- 0.11 | 49% | -0.23 +/- 0.22 |
| dwarves | -2.04 +/- 0.40 | -0.17 +/- 0.14 | 26% | -0.64 +/- 0.50 |
| treants | -1.69 +/- 0.39 | -0.18 +/- 0.15 | 45% | -0.40 +/- 0.33 |
| faeries | -0.59 +/- 0.37 | -0.20 +/- 0.24 | 72% | -0.28 +/- 0.33 |
| animals | -2.59 +/- 0.39 | -0.31 +/- 0.18 | 44% | -0.71 +/- 0.39 |
| mages | -2.34 +/- 0.42 | -0.77 +/- 0.30 | 80% | -0.96 +/- 0.36 |
| royals | -2.50 +/- 0.43 | -1.26 +/- 0.39 | 84% | -1.49 +/- 0.45 |

No build does better than playing as always. Scam and Echowood cost least. Royals and Mages cost
places even when only gone for once their key card is there.

## Specialists

    cp -n data/player-varied.pt data/dwarves.pt
    python -m brawlin player improve --build dwarves --hours 12 --themes 0.5 --out data/dwarves.pt \
        --champion data/champion-themed.pt --placer data/placer.pt --finisher data/finisher.npz ...

Boards that are given away, and three rounds of being pushed, did not change what the player goes for
in four hours of training: it stayed level with its champion, and no build got better places. It
sees that such boards are good, but nobody in its games plays one well from the start.

So a copy of it becomes a specialist ([specialist.py](../brawlin/specialist.py)):

- **A bonus.** A game counts as if it had ended up to `--bonus` places better, 2 by default, when the
  last board was one of the build. All of it is for a card that the build is about and three others.
  For less there is a part of it, from the first card on. First place is the best there is, so a win counts the same with any board.
- **It fades.** The bonus is full for 40% of the hours, then falls, and is gone after 70%. The rest
  is only about places, so what the network believes at the end is not flattered.
- **What it tries.** The one option of a search that is there by chance is one that brings a card of
  the build, if there is any. With `--themes`, the gifts and the pushes are all about this build.
- **A push.** In a trial, all four players who got a whole board with Lordy sold the Dwarves again.
  So in games with themes, up to three seats are pushed from round 4 until the end of the game, also
  those who get a board: every card of the build is likelier by exp(3), one that it is about by
  exp(4.5). The search starts from these chances and changes them as always, so what is learned is
  the push as far as the search agrees. It fades with the bonus. Then only the gifts are left.
- **Whom it meets.** Four of the eight seats are for the champion, not two: it has to be good among
  players who play as always.

The hours count from the start of the specialist, whatever its copy had learned for. The same command
goes on after a stop; without `--build`, it would start again as an ordinary player.

The log tells three things more. `bonus` is what is left of it. `its dwarves` is how often a last
board was one of the build, in games without gifts or a push, the average place with it, that of the
others, and how many `cards` of the build the last boards had on average, which moves first.
`champion's dwarves` is the same for the champion. Do not compare the two places of one player: who
gets a build together has lasted for a while. What counts is `player ahead of champion`, which always
goes by the real places, once the bonus is gone.

A trial with a small network, 25 minutes on a CPU: the Dwarves on its last boards went from 0.1 to 4
while the bonus lasted, at the cost of one to one and a half places, and fell to 2.7 in the eight
minutes after it. The champion had 0.2 all the time. Boards with Lordy stayed rare, 2 to 6%. So the
training moves the player; whether a build is good only a long run with the large one can say.

Then there are three ways it can end:

| ahead of the champion | plays the build | so |
| --- | --- | --- |
| level or better | more often than the champion | it is good: let the player learn from it and meet it |
| behind | more often | not worth it in our engine, even when practised |
| level | no more than the champion | it left the build as soon as nothing was paid for it |

## Who finishes the turns

After the option that a search tries, about five more decisions follow until the turn ends (one time
in ten eleven or more). By default the trained player makes them. Once the large player is two places
better, that says little about what an option is worth to *it*: a card may be good only with what the
player, but not `trained`, would do next.

The large player cannot do this itself: each line of a search would ask the GPU about six times
instead of once. So a small network copies it, of the kind that the compiled engine asks without a
GPU:

    python -m brawlin finisher --hours 0.5 --player data/player.pt --placer data/placer.pt --device cuda:0
    python -m brawlin duel finisher trained --finisher data/finisher.npz
    python -m brawlin duel searcher player --finisher data/finisher.npz --device cuda:0
    python -m brawlin player improve --finisher data/finisher.npz ...

The large player plays for everyone, half of the games with one choice in ten left to chance, and the
small network learns the chances it gives to the options. It sees what `trained` sees, which is less
than the large one, but is a little wider (`--size`: 24 numbers for a card, layers of 128 and 32). `agrees` says how
often both would play the same in games it never learned from, and `trained agrees` the same for the
trained player: that is the number to beat.

It is a copy of the player at one moment. When the player has become much better, make a new one.
`duel`, `boards` and `judge` take `--finisher` as well, for the search only.

Does it matter who finishes? `trained` with the search of the critic played against `trained`
without one, 1,000 games each. The weak finisher is the [first copy of our own play](learning.md),
3.14 ± 0.07 places worse than `trained`:

| Turns finished by | Ahead of `trained` |
|---|---|
| A player 3.1 places weaker | 0.34 ± 0.09 |
| `trained`, as strong as the one who searches | **0.51 ± 0.09** |

So a search gains a third less with a finisher that is far behind. It still gains something.

And can a small network play like a large one? Only a small, weak one of the large kind could be tried
here (3 layers of width 96). After 9 minutes its copy chose the same in 86% of the decisions, `trained`
in 55%, and it was as strong: 1.28 ± 0.12 places behind `trained`, the player itself 1.32 ± 0.34. How
well this goes with the real one is not known yet.

That copy was wide. The same 168,000 decisions taught networks of four sizes:

| Size | Agrees | Ahead of `trained` | A move takes |
|---|---|---|---|
| `trained` itself | | | 25 µs |
| 12, 96, 48 | 85.3% | -1.33 ± 0.12 | 33 µs |
| **24, 128, 32** | 86.3% | -1.25 ± 0.12 | 39 µs |
| 32, 192, 48 | 86.1% | -1.20 ± 0.12 | 56 µs |
| 32, 256, 64 | 86.9% | -1.27 ± 0.12 | 76 µs |

More width hardly helps, and most of what a search costs the processor is finishing turns. For a
better player, a wider one may be worth another try.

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

If the network remembers the games that it learned from, `surprise, places` falls in the training
while it judges new positions worse, and with them the search.

The first file plays new games, with the seats and the search of the training. Then all files say
how these will end:

- `surprise, places` is the number of the training, but for games that are new. If it is much
  higher here, the network remembers.
- `against the first` compares the others with the first one in the same games. If an older network
  is less surprised, training has made the judge worse.
- `only the round` knows how often each place follows in each round of these games, and nothing else.

The first long run did (160 new games):

| Player | `surprise, places` | Explained |
|---|---|---|
| Before improving | **1.70** | **0.36** |
| After 1.7 hours, 4 worlds | 1.87 | 0.33 |
| After 2.7 hours, the last with 16 worlds | 2.10 | 0.26 |
| Only the round | 1.92 | 0.11 |

In the training it was 1.37 by then, and went on falling.

## Looking at its boards

    python -m brawlin boards player --games 200 --device cuda:0

It plays games and tells what the winners' boards have in common at the end: characters,
treasures, the largest tribe. It shows some in full (`--show`), with `*` for upgraded characters.
`--player data/player-copy.pt` looks at another file, `--against trained` gives four of the seats
to someone else, and then the wins are counted too. `--hero "Peter Pants"` gives that hero to one
seat in every game and shows where it ended and with which boards, the best first.

## In a real game

    python -m brawlin practice player --player data/player.pt --placer data/placer.pt --games 200
    python -m brawlin play --strategy player --player data/player.pt --placer data/placer.pt

The first command [needs no server](practice.md). The second plays Practice games on it, by the same
rules as the other bots ([win-rate.md](win-rate.md)). It chooses without a search.

It takes the hero with which the player itself expects the best place, on average over 32 first
shops. The player learned that from its own games, in which heroes are dealt by chance. Six heroes
came to the engine later (The Fates, Mordred, Mad Catter, Mihri, Apocalypse and The Sphinx) and are
in none of the games of the networks so far: those count as average, until a network has trained with
them (`UNTRAINED` in `large.py`). It never skips the choice, because the server
then gives Iggy, the hero of the tutorial.

[`large.py`](../brawlin/large.py) turns what the server shows into a shop of the engine. Some things
that the network sees are never shown. The bot remembers the spells and purchases of the round, and
reads from the first shop what fights gave to new characters. In a game in the
engine with the networks of `player-placed` it then chose the same as with everything known in 94% of
686 decisions (a small test network: 98% of 1,630 in two games). If the engine cannot show
a shop, the trained player decides, and a warning is logged.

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

- The search finishes its turns with a small network, at best a copy of the large one.
- Opponents are only itself, the trained player and the champion. The other bots exist only in Python.
