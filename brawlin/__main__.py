"""python -m brawlin <command>

catalog <sharedassets1.assets> | log <capture, recording or bot log>
login | play | stats
"""

import argparse
import getpass
import logging
import sys
from pathlib import Path

from . import catalog, harness, login, session, stats
from .bot import NotPractice, RandomBot, ShopBot, Stuck
from .client import GameClient
from .gamelog import GameLog
from .journal import Journal

ACCOUNT = "data/bot-account.txt"
PACE = 3.0  # seconds between moves, about as fast as a person in our captures


def main() -> int:
    parser = argparse.ArgumentParser(prog="brawlin")
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("catalog", help="extract cards from the install")
    extract.add_argument("assets", help="path to sharedassets1.assets")
    extract.add_argument("--out", default="data")
    log = commands.add_parser("log", help="print a game as a readable log")
    log.add_argument("file", help="a .pcapng capture, record_*.txt, or bot .jsonl")
    log.add_argument("--cards", default="data/cards.json")
    play = commands.add_parser("play", help="play Practice games on the server")
    play.add_argument("--cards", default="data/cards.json")
    play.add_argument("--logs", default="logs")
    play.add_argument("--random", action="store_true", help="play random moves")
    play.add_argument(
        "--games", type=int, default=1, choices=range(1, harness.MOST_GAMES + 1),
        metavar="N", help=f"how many, one after another (at most {harness.MOST_GAMES})",
    )  # fmt: skip
    play.add_argument("--label", default="", help="a name for this version in stats")
    results = commands.add_parser("stats", help="compare versions by their game logs")
    results.add_argument("--cards", default="data/cards.json")
    results.add_argument("--logs", default="logs")
    sign_in = commands.add_parser("login", help="sign the bot's account in, once")
    for command in (play, sign_in):
        command.add_argument("--account", default=ACCOUNT, help="login token file")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.command == "catalog":
        cards = catalog.extract(args.assets)
        catalog.save(cards, args.out)
        print(f"{len(cards)} cards written to {args.out}")
        return 0
    if args.command == "play":
        return _play(args)
    if args.command == "login":
        return _login(args)
    if args.command == "stats":
        return _stats(args)

    known = catalog.load(args.cards) if Path(args.cards).exists() else {}
    if not known:
        print("No card catalog; run the catalog command for names.", file=sys.stderr)
    decoded = session.load(args.file)
    for line in GameLog(decoded, known).lines():
        print(line)
    print(
        f"\n{len(decoded.events)} messages decoded, {len(decoded.errors)} errors, "
        f"{decoded.missing} missing, {decoded.duplicates} resends ignored",
        file=sys.stderr,
    )
    for error in decoded.errors:
        print(f"  {error}", file=sys.stderr)
    return 1 if decoded.errors or decoded.missing else 0


def _login(args: argparse.Namespace) -> int:
    if not sys.stdin.isatty():
        # Otherwise getpass could show the password, or take it from a script.
        print("Run this in a terminal and type the password there.", file=sys.stderr)
        return 1
    print("Sign in with the bot's account. The password is not shown or saved.")
    try:
        login.remember(input("Email: ").strip(), getpass.getpass(), args.account)
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.", file=sys.stderr)
        return 1
    except (login.LoginError, OSError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    print(f"Signed in. A login token is saved in {args.account}: keep it private.")
    return 0


def _play(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not Path(args.cards).exists():
        print("No card catalog; run the catalog command first.", file=sys.stderr)
        return 1
    cards = catalog.load(args.cards)
    bot = RandomBot if args.random else ShopBot
    # Taken now: the code may be edited while a long run is playing.
    about = {
        "strategy": bot.strategy,
        "strategy_version": harness.version(),
        "label": args.label,
    }

    def one_game() -> int:
        account = login.log_in(args.account)
        host, port = login.request_practice(account)
        with Journal.create(args.logs, cards, **about) as journal:
            print(f"Logging to {journal.path}")
            ticket = account.session_ticket
            with GameClient(host, port, ticket, journal=journal) as game:
                placement = bot(game, cards, pace=PACE).play()
        print(f"Finished in place {placement}")
        return placement

    try:
        finished = harness.run(one_game, args.games)
    except (login.LoginError, NotPractice, Stuck, OSError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped: left the game.", file=sys.stderr)
        return 1
    if args.games > 1:
        print(f"{finished} of {args.games} games finished")
    return 0


def _stats(args: argparse.Namespace) -> int:
    if not Path(args.cards).exists():
        print("No card catalog; run the catalog command first.", file=sys.stderr)
        return 1
    for line in stats.report(stats.load(args.logs, catalog.load(args.cards))):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
