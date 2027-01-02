# Against people's boards

    python -m brawlin people --player data/player.pt --placer data/placer.pt --games 40

Duels only compare our players with each other, and a style that wins there may lose to what people
build. The game keeps a recording of every match, which shows both boards of each of our fights. So
[`people.py`](../brawlin/people.py) lets a player play games of its own, and every board it ends a turn
with fights all boards that people had in that same round. It needs no server.

- Boards are only compared within a round: an early board may be good because the game ends early.
- Every board of people counts the same, and a draw is half a win. The range in brackets is for 95%,
  from drawing whole recorded games again, as the boards of one game are alike.
- Boards of bots and of players who were out already are left out.
- The player's boards are from all its seats that are still in, so those who do badly drop out of the
  later rounds. The same is true of people.
- What a recording does not show is missing: an opponent's hand, and what its Chupacabra gave to
  Monsters that are summoned later. A few cards are ignored ([fight.md](fight.md#what-is-missing)),
  so some of people's boards are a bit stronger than here.
- It says how good the boards are, not what place the player would reach among people.
