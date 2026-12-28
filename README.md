# brawlin

Protocol tools, and later a practice-mode bot, for Storybook Brawl on the fan
server. Python 3.12+, no dependencies
(only learning from recordings needs numpy).

```powershell
# Extract the card catalog from the installed game into data/ (once)
python -m brawlin catalog "<install>\storybookBrawl_Data\sharedassets1.assets"

# Print a capture as a turn-by-turn game log
python -m brawlin log captures\game.pcapng

# The same for a match the game recorded itself (it saves every one)
python -m brawlin log "$env:USERPROFILE\AppData\LocalLow\Good Luck Games\Storybook Brawl\record_<guid>.txt"

# Record a new capture (elevated PowerShell, before logging in)
.\scripts\capture.ps1 -Name my-game

python -m unittest
```

`captures/`, `logs/` and `data/` are git-ignored. **Captures and the game's
recordings contain your login token**, so do not commit or share them.

## Client

`brawlin.client.GameClient` connects to a game server, keeps the connection alive
and exchanges messages. The tests run it against the fake server in `tests/`, never
the live one.

`brawlin.state.GameState` turns the messages into the current game: shop, board,
hand, treasures, gold, health and any pending choice.

`brawlin.moves.legal_moves` lists every legal move in that state, and
`brawlin.bot.RandomBot` plays random ones until the game ends. The tests
use the simulated game in `tests/fake_game.py`; it has also played one live Practice
game.

`brawlin.evaluate.Evaluator` scores a board and what a card would add to it.
[docs/evaluation.md](docs/evaluation.md) explains the score and how well it predicts
fights.

`brawlin.policy.ShopPolicy` uses that and our own player's habits to decide when to buy,
cast, roll, sell and lock, and `brawlin.bot.ShopBot` plays by it: see
[docs/shop.md](docs/shop.md). `brawlin.royals.RoyalsPolicy` goes for one build:
see [docs/royals.md](docs/royals.md).

`brawlin.fight.Fight` plays fights in memory, to practise without a server:
see [docs/fight.md](docs/fight.md).
`brawlin.shop.Shop` does the same for the rounds of shopping in between:
see [docs/shop-engine.md](docs/shop-engine.md).
`brawlin.game.Game` puts both together: eight bots play until one is left, see
[docs/game.md](docs/game.md).

`python -m brawlin league shop royals random` lets bots play each other that way, many
games at once, and ranks them: see [docs/league.md](docs/league.md).
`python -m brawlin learn <folder>` trains a player on recorded games, see
[docs/learning.md](docs/learning.md), and `python -m brawlin train` lets it improve in
league games, see [docs/training.md](docs/training.md).

## Playing a Practice game

```powershell
python -m brawlin login   # once: asks for the bot account's email and password
python -m brawlin play
```

`login` signs in and saves a login token in `data/bot-account.txt`, as the game's
"remember me" does. The password is not saved. Keep the token file private: it works
like a password. `play` plays one Practice game on the community server, with moves at
least three seconds apart; `--strategy` picks `shop` (the default), `royals`,
`trained` or `ahead` (both need numpy) or `random`. The operator allows Practice
and agreed private games, not public ones: see
[docs/login.md](docs/login.md#permission-and-limits) for the terms.

If the connection drops, the bot rejoins the same game, at most three times. It leaves
and stops with an error when the server turns it away, stops answering, puts it in
another game, or the game passes an hour. Ctrl+C leaves the game too.

`play --group NAME` joins a private game that somebody hosts, instead of Practice: see
[docs/login.md](docs/login.md#the-bot-as-a-guest).

`play --games 20` plays that many, one after another, and `python -m brawlin stats`
compares versions of the bot: see [docs/win-rate.md](docs/win-rate.md).

## The compiled engine

`engine/` is the start of a much faster game engine in Rust, for fights, the shop,
whole games, the learned players and their search. It is optional: only `fast.py`,
`fast_shop.py`, `fast_game.py`, `fast_player.py` and `fast_search.py` use it.
With [Rust](https://rustup.rs) installed:

```powershell
cargo build --release --manifest-path engine/Cargo.toml
```

See [docs/fast-engine.md](docs/fast-engine.md). `python -m brawlin value` uses it to teach a
network what positions are worth ([docs/value.md](docs/value.md)), and `player` to teach a large
player with a search ([docs/player.md](docs/player.md)).

## Game logs

`brawlin.journal.Journal` writes a bot's game to `logs/` as JSON lines, one file per
game: every message received and sent (raw hex and decoded), the full state at the
start and end of each turn, each move the bot chose, and the outcome.

```python
with Journal.create("logs", cards) as journal:
    with GameClient(host, port, token, journal=journal) as game:
        RandomBot(game, cards).play()
```

`python -m brawlin log logs\<file>.jsonl` prints one as a readable game.
`journal.replay(path)` rebuilds the state at each turn from the raw messages, offline.
The login token is masked, but player names are not. `logs/` is git-ignored.

The protocol is documented in [docs/protocol.md](docs/protocol.md).
