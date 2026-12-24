# brawlin

Protocol tools, and later a practice-mode bot, for Storybook Brawl on the fan
server. Python 3.12+, no dependencies.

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

`captures/` and `data/` are git-ignored. **Captures and the game's
recordings contain your login token**, so do not commit or share them.

## Client

`brawlin.client.GameClient` connects to a game server, keeps the connection alive
and exchanges messages. It has only been run against the fake server in `tests/`,
never the live one. It has no default address and does not log in: see
[docs/login.md](docs/login.md) first, including asking the server's operator.

`brawlin.state.GameState` turns the messages into the current game: shop, board,
hand, treasures, gold, health and any pending choice.

`brawlin.moves.legal_moves` lists every legal move in that state, and
`brawlin.bot.RandomBot` plays random ones until the game ends. The bot has only
played the simulated game in `tests/fake_game.py`.

The protocol is documented in [docs/protocol.md](docs/protocol.md).
