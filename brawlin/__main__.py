"""python -m brawlin <command>

catalog <sharedassets1.assets> | log <capture, recording or bot log>
login | play | stats | league | learn | train | value | player | duel | boards | builds | judge
"""

import argparse
import getpass
import logging
import sys
from pathlib import Path

from . import catalog, group, harness, league, login, public, session, stats
from .bot import BOTS, NotPractice, Stuck
from .client import GameClient
from .fast import NotBuilt
from .gamelog import GameLog
from .journal import Journal

ACCOUNT = "data/bot-account.txt"
PACE = 3.0  # seconds between moves, about as fast as a person in our captures
FASTEST = 1.0  # what a game with a turn timer needs, and private games use
PAUSE = 2.0  # before the first move, in case the last fight is still being shown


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
    play.add_argument("--strategy", choices=BOTS, default="shop")
    play.add_argument(
        "--games", type=int, default=1, choices=range(1, harness.MOST_GAMES + 1),
        metavar="N", help=f"how many, one after another (at most {harness.MOST_GAMES})",
    )  # fmt: skip
    play.add_argument(
        "--pace", type=float, default=None, metavar="SECONDS",
        help=f"between moves without a turn timer (default {PACE:g}, with people "
        f"{FASTEST:g}, least {FASTEST:g})",
    )  # fmt: skip
    play.add_argument(
        "--people", action="store_true",
        help="go on if other people are in the game: only if the operator agreed to it",
    )
    kind = play.add_mutually_exclusive_group()
    kind.add_argument(
        "--public", action="store_true",
        help="wait in the queue for a public game, as people do, not Practice",
    )  # fmt: skip
    kind.add_argument(
        "--group", metavar="NAME",
        help="join the private game that someone hosts under this name, not Practice",
    )  # fmt: skip
    play.add_argument(
        "--name", default="Kairobit", help="for --group: shown in its lobby"
    )
    play.add_argument("--label", default="", help="a name for this version in stats")
    play.add_argument("--player", default="data/player.pt", help="for --strategy player")
    play.add_argument("--placer", help="for it too: places its characters, not the rules")
    results = commands.add_parser("stats", help="compare versions by their game logs")
    results.add_argument("--cards", default="data/cards.json")
    results.add_argument("--logs", default="logs")
    contest = commands.add_parser("league", help="let bots play each other, offline")
    contest.add_argument(
        "entrants", nargs="*", metavar="bot",
        help=f"{', '.join(league.PLAYERS)}, or with other weights: shop:roll=1.5",
    )  # fmt: skip
    contest.add_argument("--games", type=int, default=100, help="how many to add")
    contest.add_argument("--workers", type=int, default=league.WORKERS)
    contest.add_argument("--cards", default="data/cards.json")
    contest.add_argument("--results", default="data/league.jsonl")
    study = commands.add_parser("learn", help="learn to choose as in recorded games")
    study.add_argument("recordings", help="folder with record_*.txt files")
    study.add_argument("--cards", default="data/cards.json")
    study.add_argument("--out", default=str(Path(__file__).with_name("imitation.npz")))
    practice = commands.add_parser("train", help="let the learned player improve")
    practice.add_argument("--minutes", type=float, default=30, help="how long to go on")
    practice.add_argument("--workers", type=int, default=league.WORKERS)
    practice.add_argument("--cards", default="data/cards.json")
    practice.add_argument("--progress", default="data/training.npz")
    practice.add_argument(
        "--out", default=str(Path(__file__).with_name("trained.npz"))
    )
    worth = commands.add_parser("value", help="teach a network what positions are worth")
    worth.add_argument("--hours", type=float, default=8, help="in all, with earlier runs")
    worth.add_argument("--device", default="cpu", help="cuda:0 for the first GPU")
    worth.add_argument("--width", type=int, default=320)
    worth.add_argument("--layers", type=int, default=8)
    worth.add_argument("--workers", type=int, default=league.WORKERS)
    worth.add_argument("--batch", type=int, default=1024)
    worth.add_argument("--keep", type=float, default=0.5, help="share of each game")
    worth.add_argument("--check-games", type=int, default=1000)
    worth.add_argument("--cards", default="data/cards.json")
    worth.add_argument("--out", default="data/value.pt")
    pupil = commands.add_parser("player", help="teach the large player")
    pupil.add_argument("stage", choices=("copy", "repair", "improve"))
    pupil.add_argument("--hours", type=float, default=1, help="with earlier runs of it")
    pupil.add_argument("--device", default="cpu", help="cuda:0 for the first GPU")
    pupil.add_argument("--actors", default="", help="for the games: cuda:0,cuda:1")
    pupil.add_argument("--workers", type=int, default=league.WORKERS)
    pupil.add_argument("--batch", type=int, default=1024)
    pupil.add_argument("--tries", type=int, help="worlds for each option, to improve")
    pupil.add_argument("--beta", type=float, help="how much their values count")
    pupil.add_argument("--check-games", type=int, default=400)
    pupil.add_argument("--cards", default="data/cards.json")
    pupil.add_argument("--start", default="data/value.pt", help="a value network")
    pupil.add_argument("--out", default="data/player.pt")
    frozen = "the player to beat, which stays as it is"
    pupil.add_argument("--champion", help=f"{frozen}; without it, the trained one")
    places = "a network that places the characters; without it, the rules do"
    pupil.add_argument("--placer", help=places)
    finishes = "a small network that finishes the turns in a search, as `finisher` makes"
    pupil.add_argument("--finisher", help=finishes)
    pupil.add_argument(
        "--themes", type=float, default=0.0, metavar="SHARE",
        help="of the games, in which some players get another board or go for a build: 0.5",
    )  # fmt: skip
    pupil.add_argument("--build", default="", help="become a specialist of it: dwarves")
    pupil.add_argument(
        "--bonus", type=float, default=2.0, metavar="PLACES",
        help="for a board of that build, at first",
    )  # fmt: skip
    short = commands.add_parser("finisher", help="copy a player into a small network")
    short.add_argument("--hours", type=float, default=0.5)
    short.add_argument("--player", default="data/player.pt")
    short.add_argument("--placer", help=places)
    short.add_argument("--device", default="cpu", help="cuda:0 for the first GPU")
    short.add_argument("--actors", default="", help="for the games: cuda:0,cuda:1")
    short.add_argument("--workers", type=int, default=league.WORKERS)
    short.add_argument("--cards", default="data/cards.json")
    short.add_argument("--out", default="data/finisher.npz", help="always starts anew")
    short.add_argument("--size", default="24,128,32", help="numbers for a card, layers")
    placing = commands.add_parser("place", help="teach a network where characters stand")
    placing.add_argument("--hours", type=float, default=1, help="with earlier runs")
    placing.add_argument("--side", default="player", help="whose boards: or trained")
    placing.add_argument("--player", default="data/player.pt")
    placing.add_argument("--device", default="cpu", help="cuda:0 for the first GPU")
    placing.add_argument("--workers", type=int, default=league.WORKERS)
    placing.add_argument("--cards", default="data/cards.json")
    placing.add_argument("--out", default="data/placer.pt", help="goes on with this one")
    test = commands.add_parser("duel", help="compare two ways to play")
    sides = "searcher, player, champion, network, critic, trained or finisher"
    test.add_argument("one", nargs="?", default="network", help=sides)
    test.add_argument("other", nargs="?", default="critic")
    test.add_argument("--games", type=int, default=400)
    test.add_argument("--tries", type=int, help="worlds for each option of a searcher")
    test.add_argument("--beta", type=float, help="how much its values count")
    test.add_argument("--first", type=int, default=0, help="for games not played before")
    test.add_argument("--device", default="cpu", help="cuda:0 for the first GPU")
    test.add_argument("--workers", type=int, default=league.WORKERS)
    test.add_argument("--cards", default="data/cards.json")
    test.add_argument("--network", default="data/value.pt")
    test.add_argument("--player", default="data/player.pt")
    test.add_argument("--champion", default="data/champion.pt", help=frozen)
    test.add_argument("--placer", help=f"for the player: {places}")
    test.add_argument("--champion-placer", help="the same for the champion")
    test.add_argument("--finisher", help=finishes)
    trial = commands.add_parser("judge", help="test networks on new games")
    trial.add_argument("files", nargs="+", help="networks; the first plays")
    trial.add_argument("--games", type=int, default=160)
    trial.add_argument("--first", type=int, default=0, help="for games not played before")
    trial.add_argument("--tries", type=int, help="worlds for each option of the search")
    trial.add_argument("--beta", type=float, help="how much their values count")
    trial.add_argument("--device", default="cpu", help="cuda:0, or cuda:0,cuda:1 for two")
    trial.add_argument("--workers", type=int, default=league.WORKERS)
    trial.add_argument("--cards", default="data/cards.json")
    trial.add_argument("--placer", help=places)
    trial.add_argument("--finisher", help=finishes)
    look = commands.add_parser("boards", help="the boards that win")
    look.add_argument("side", nargs="?", default="player", help=sides)
    look.add_argument("--against", help="on four of the eight seats")
    look.add_argument("--hero", default="", help="only boards with it, won or not")
    look.add_argument("--games", type=int, default=200)
    look.add_argument("--show", type=int, default=5, help="boards to show in full")
    look.add_argument("--first", type=int, default=0, help="for games not played before")
    look.add_argument("--device", default="cpu", help="cuda:0 for the first GPU")
    look.add_argument("--workers", type=int, default=league.WORKERS)
    look.add_argument("--cards", default="data/cards.json")
    look.add_argument("--network", default="data/value.pt")
    look.add_argument("--player", default="data/player.pt")
    look.add_argument("--champion", default="data/champion.pt", help=frozen)
    look.add_argument("--placer", help=f"for the player: {places}")
    look.add_argument("--champion-placer", help="the same for the champion")
    look.add_argument("--finisher", help=finishes)
    real = commands.add_parser(
        "people", help="a player's boards against those people had, by round, offline"
    )
    real.add_argument("side", nargs="?", default="player", help=sides)
    real.add_argument("--recordings", nargs="+", metavar="FILE", help="or folders of them")
    real.add_argument("--games", type=int, default=40, help="of the player")
    real.add_argument("--first", type=int, default=0, help="for games not played before")
    real.add_argument("--show", type=int, default=5, help="of people's hardest boards")
    real.add_argument("--device", default="cpu", help="cuda:0 for the first GPU")
    real.add_argument("--workers", type=int, default=league.WORKERS)
    real.add_argument("--cards", default="data/cards.json")
    real.add_argument("--network", default="data/value.pt")
    real.add_argument("--player", default="data/player.pt")
    real.add_argument("--champion", default="data/champion.pt", help=frozen)
    real.add_argument("--placer", help=f"for the player: {places}")
    real.add_argument("--champion-placer", help="the same for the champion")
    real.add_argument("--finisher", help=finishes)
    plan = commands.add_parser(
        "builds", help="how far someone gets who goes for one build, offline"
    )
    plan.add_argument("builds", nargs="*", help="like dwarves or treants; all if none")
    plan.add_argument("--games", type=int, default=200, help="for each build and way")
    plan.add_argument("--first", type=int, default=0, help="for games not played before")
    plan.add_argument("--since", type=int, default=6, help="the round to commit in")
    plan.add_argument("--pull", type=float, help="how strongly he wants its cards")
    plan.add_argument("--side", choices=("player", "trained"), default="player")
    plan.add_argument("--device", default="cpu", help="cuda:0 for the first GPU")
    plan.add_argument("--workers", type=int, default=league.WORKERS)
    plan.add_argument("--cards", default="data/cards.json")
    plan.add_argument("--player", default="data/player.pt")
    plan.add_argument("--placer", help=places)
    solo = commands.add_parser(
        "practice", help="play against recorded boards of Practice bots, offline"
    )
    solo.add_argument("side", nargs="?", default="player", help=sides)
    solo.add_argument("--games", type=int, default=400)
    solo.add_argument("--first", type=int, default=0, help="for games not played before")
    solo.add_argument("--tries", type=int, help="worlds for each option of a searcher")
    solo.add_argument("--beta", type=float, help="how much its values count")
    solo.add_argument("--device", default="cpu", help="cuda:0 for the first GPU")
    solo.add_argument("--workers", type=int, default=league.WORKERS)
    solo.add_argument("--cards", default="data/cards.json")
    solo.add_argument("--network", default="data/value.pt")
    solo.add_argument("--player", default="data/player.pt")
    solo.add_argument("--champion", default="data/champion.pt", help=frozen)
    solo.add_argument("--placer", help=f"for the player: {places}")
    solo.add_argument("--champion-placer", help="the same for the champion")
    solo.add_argument("--finisher", help=finishes)
    solo.add_argument("--learn-from", metavar="FOLDER", help="recordings: only read the "
                      "bots' boards from them and from logs/, and save those")  # fmt: skip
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
    if args.command == "league":
        return _league(args)
    if args.command == "learn":
        return _learn(args)
    if args.command == "train":
        return _train(args)
    if args.command == "value":
        return _value(args)
    if args.command == "player":
        return _player(args)
    if args.command == "place":
        return _place(args)
    if args.command == "finisher":
        return _finisher(args)
    if args.command == "judge":
        return _judge(args)
    if args.command == "boards":
        return _boards(args)
    if args.command == "people":
        return _people(args)
    if args.command == "builds":
        return _builds(args)
    if args.command == "duel":
        return _duel(args)
    if args.command == "practice":
        return _practice(args)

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
    usual = FASTEST if args.public or args.group is not None else PACE
    pace = usual if args.pace is None else args.pace
    if args.pace is not None and not FASTEST <= pace <= 60:
        print(f"--pace must be from {FASTEST:g} to 60 seconds.", file=sys.stderr)
        return 1
    if args.group is not None and not args.group.strip():
        print("--group needs the name of the group.", file=sys.stderr)
        return 1
    people = args.people or args.public or args.group is not None
    if people and not args.public and args.games > 1:
        print("With other people, play one game at a time.", file=sys.stderr)
        return 1
    cards = catalog.load(args.cards)
    bot = BOTS[args.strategy]
    if args.strategy == "player":
        bot = bot.using(cards, args.player, args.placer)
    try:
        bot.prepare()  # before a game waits for us
    except (ImportError, OSError, NotBuilt, ValueError) as error:
        print(f"The {bot.strategy} bot cannot play: {error}", file=sys.stderr)
        return 1
    # Taken now: the code may be edited while a long run is playing.
    about = {
        "strategy": bot.strategy,
        "strategy_version": harness.version(bot.files),
        "label": args.label,
    }

    def one_game() -> int:
        account = login.log_in(args.account)
        if args.public:
            with public.waiting(account) as ticket:
                print("In the queue. Waiting for a game.", flush=True)
                address = public.wait(ticket)
            return in_game(account, *address)
        if args.group is None:
            return in_game(account, *login.request_practice(account))
        with group.joined(account, args.group, args.name) as lobby:
            print("In the group. Waiting for the host to start the game.")
            return in_game(account, *group.wait(lobby))

    def in_game(account: login.Account, host: str, port: int) -> int:
        with Journal.create(args.logs, cards, **about) as journal:
            print(f"Logging to {journal.path}")
            ticket = account.session_ticket
            with GameClient(host, port, ticket, journal=journal) as game:
                options = {"pace": pace, "pause": PAUSE, "people": people}
                placement = bot(game, cards, **options).play()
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


def _league(args: argparse.Namespace) -> int:
    """Play if bots are named, and show the ranking either way."""
    if not Path(args.cards).exists():
        print("No card catalog; run the catalog command first.", file=sys.stderr)
        return 1
    failed = False
    if args.entrants:
        try:
            if args.games < 1 or args.workers < 1:
                raise ValueError("--games and --workers must be at least 1")
            entrants = [league.Entrant.parse(text) for text in args.entrants]
            games = league.play(
                entrants, args.games, args.cards, args.results, args.workers
            )
            for count, _ in enumerate(games, 1):
                if count % 20 == 0:
                    print(f"{count} of {args.games} games", file=sys.stderr)
        except (ValueError, RuntimeError) as error:
            print(f"Stopped: {error}", file=sys.stderr)
            failed = True
        except KeyboardInterrupt:
            print("Stopped. The games so far are saved.", file=sys.stderr)
    for line in league.report(
        league.load(args.results), league.engine_version(args.cards)
    ):
        print(line)
    return int(failed)


def _learn(args: argparse.Namespace) -> int:
    try:
        from . import imitate
    except ImportError as error:
        print(f"Learning needs numpy: {error}", file=sys.stderr)
        return 1
    if not Path(args.cards).exists():
        print("No card catalog; run the catalog command first.", file=sys.stderr)
        return 1
    recordings = sorted(Path(args.recordings).glob("record_*.txt"))
    try:
        model = imitate.learn(recordings, args.cards)
    except ValueError as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    model.save(args.out)
    print(f"Saved in {args.out}")
    return 0


def _train(args: argparse.Namespace) -> int:
    try:
        from . import train
    except ImportError as error:
        print(f"Training needs numpy: {error}", file=sys.stderr)
        return 1
    if not Path(args.cards).exists():
        print("No card catalog; run the catalog command first.", file=sys.stderr)
        return 1
    try:
        for now in train.train(args.cards, args.progress, args.minutes, args.workers):
            print(", ".join(f"{k} {v}" for k, v in now.items()), flush=True)
    except KeyboardInterrupt:
        print("Stopped. The last round is saved.", file=sys.stderr)
    if not Path(args.progress).exists():
        return 1
    train.Trainer.load(args.progress).player().save(args.out)
    print(f"Saved in {args.out}")
    return 0


def _value(args: argparse.Namespace) -> int:
    try:
        from . import value
    except ImportError as error:
        print(f"The value network needs numpy and torch: {error}", file=sys.stderr)
        return 1
    if not Path(args.cards).exists():
        print("No card catalog; run the catalog command first.", file=sys.stderr)
        return 1
    try:
        for now in value.train(
            args.cards, args.out, args.hours, args.workers, args.device,
            value.Size(args.width, args.layers), check_games=args.check_games,
            batch=args.batch, keep=args.keep,
        ):  # fmt: skip
            print(", ".join(f"{k} {_short(v)}" for k, v in now.items()), flush=True)
    except (NotBuilt, ValueError, RuntimeError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped. It goes on from the last check next time.", file=sys.stderr)
    return 0


def _player(args: argparse.Namespace) -> int:
    try:
        from . import player_training

        for now in player_training.train(
            args.stage, args.cards, args.out, args.hours, args.workers, args.device,
            [name for name in args.actors.split(",") if name], args.start,
            batch=args.batch, check_games=args.check_games, champion=args.champion,
            placer=args.placer, finisher=args.finisher, themes=args.themes,
            build=args.build, bonus=args.bonus, **_search(args),
        ):  # fmt: skip
            print(", ".join(f"{k} {_short(v)}" for k, v in now.items()), flush=True)
    except (ImportError, OSError, NotBuilt, ValueError, RuntimeError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped. It goes on from the last report next time.", file=sys.stderr)
    return 0


def _place(args: argparse.Namespace) -> int:
    try:
        from . import placing_training

        for now in placing_training.train(
            args.cards, args.out, args.hours, args.workers, args.side, args.player,
            args.device,
        ):  # fmt: skip
            print(", ".join(f"{k} {_short(v)}" for k, v in now.items()), flush=True)
    except (ImportError, OSError, NotBuilt, ValueError, RuntimeError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped. It goes on from the last report next time.", file=sys.stderr)
    return 0


def _finisher(args: argparse.Namespace) -> int:
    try:
        from . import finisher

        for now in finisher.train(
            args.cards, args.out, args.hours, args.workers, args.player, args.placer,
            args.device, [name for name in args.actors.split(",") if name],
            finisher.Size(*map(int, args.size.split(","))),
        ):  # fmt: skip
            print(", ".join(f"{k} {_short(v)}" for k, v in now.items()), flush=True)
    except (ImportError, OSError, NotBuilt, TypeError, ValueError, RuntimeError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped. The file is from the last report.", file=sys.stderr)
    return 0


def _search(args: argparse.Namespace) -> dict:
    """The settings of a search that were given."""
    given = {"tries": args.tries, "beta": args.beta}
    return {name: value for name, value in given.items() if value is not None}


def _networks(args: argparse.Namespace) -> dict[str, str]:
    names = "network", "player", "champion", "placer", "champion placer", "finisher"
    return {name: getattr(args, name.replace(" ", "_")) for name in names}


def _duel(args: argparse.Namespace) -> int:
    try:
        from . import duel

        for now in duel.duel(
            args.one, args.other, args.games, args.cards,
            _networks(args),
            args.device, args.workers, args.first, **_search(args),
        ):  # fmt: skip
            line = ", ".join(f"{name} {_short(value)}" for name, value in now.items())
            print(f"{args.one} against {args.other}: {line}", flush=True)
    except (ImportError, FileNotFoundError, ValueError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    return 0


def _people(args: argparse.Namespace) -> int:
    try:
        from . import people

        files = []
        for path in map(Path, args.recordings or [people.FOLDER]):
            files += sorted(path.glob("record_*.txt")) if path.is_dir() else [path]
        found, games = people.from_files(files, catalog.load(args.cards))
        print(f"{len(found)} boards from {games} games against people", flush=True)
        table, failed = people.measure(
            found, args.side, args.games, args.cards, _networks(args), args.device,
            args.workers, args.first,
        )  # fmt: skip
        for line in people.report(found, table, args.show):
            print(line)
        if failed:
            print(f"the engine could not finish {failed} games", file=sys.stderr)
    except (ImportError, OSError, NotBuilt, ValueError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    return 0


def _practice(args: argparse.Namespace) -> int:
    try:
        from . import practice

        if args.learn_from:
            files = [*Path(args.learn_from).glob("record_*.txt"), *Path("logs").glob("*.jsonl")]
            found = practice.learned(sorted(files), catalog.load(args.cards))
            practice.save(found)
            print(f"{len(found['boards'][0])} games, saved in {practice.BOARDS}")
            return 0
        score = practice.measure(
            args.side, args.games, args.cards, _networks(args), args.device,
            args.workers, args.first, **_search(args),
        )  # fmt: skip
        for line in score.lines():
            print(line)
    except (ImportError, OSError, NotBuilt, ValueError, RuntimeError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    return 0


def _judge(args: argparse.Namespace) -> int:
    try:
        from . import judging

        result = judging.judged(
            args.files, args.games, args.cards, args.device.split(","), args.workers,
            args.first, placer=args.placer, finisher=args.finisher, **_search(args),
        )  # fmt: skip
        for line in judging.report(result):
            print(line)
    except (ImportError, OSError, NotBuilt, ValueError, RuntimeError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    return 0


def _boards(args: argparse.Namespace) -> int:
    try:
        from . import boards

        found, failed = boards.winners(
            args.side, args.games, args.cards,
            _networks(args),
            args.against, args.device, args.workers, args.first, args.hero,
        )  # fmt: skip
        told = boards.of_hero if args.hero else boards.report
        for line in told(found, args.show):
            print(line)
    except (ImportError, OSError, NotBuilt, ValueError, RuntimeError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    if failed:
        print(f"{failed} games could not be finished", file=sys.stderr)
    return 0


def _builds(args: argparse.Namespace) -> int:
    try:
        from . import commitment
        from .builds import BUILDS, PULL, Build

        pull = PULL if args.pull is None else args.pull
        ways = [
            Build(name, pull=pull, since=since, seen=seen)
            for name in args.builds or BUILDS
            for since, seen in ((args.since, False), (3, True))
        ]
        networks = {"player": args.player, "placer": args.placer}
        now = []
        for now in commitment.measure(
            ways, args.games, args.cards, networks,
            args.side, args.device, args.workers, args.first,
        ):  # fmt: skip
            print(f"{now[0]['games']} of {args.games} games", file=sys.stderr, flush=True)
        for line in commitment.report(now):
            print(line)
    except (ImportError, OSError, NotBuilt, ValueError, RuntimeError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 1
    return 0


def _short(value) -> str:
    if isinstance(value, dict):
        return " ".join(f"{name}: {number:.3f}" for name, number in value.items())
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main())
