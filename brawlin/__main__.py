"""python -m brawlin catalog <sharedassets1.assets> | log <capture or recording>"""

import argparse
import sys
from pathlib import Path

from . import catalog, session
from .gamelog import GameLog


def main() -> int:
    parser = argparse.ArgumentParser(prog="brawlin")
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("catalog", help="extract cards from the install")
    extract.add_argument("assets", help="path to sharedassets1.assets")
    extract.add_argument("--out", default="data")
    log = commands.add_parser("log", help="print a game as a readable log")
    log.add_argument("file", help="a .pcapng capture or the game's record_*.txt")
    log.add_argument("--cards", default="data/cards.json")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.command == "catalog":
        cards = catalog.extract(args.assets)
        catalog.save(cards, args.out)
        print(f"{len(cards)} cards written to {args.out}")
        return 0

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


if __name__ == "__main__":
    raise SystemExit(main())
