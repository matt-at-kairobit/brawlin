"""How fast this computer is at what training on search needs (BRAW-27).

    python scripts/bench.py data/cards.json

Plays a few games in memory, one per processor core, and tries out what a search would
do. With PyTorch it also times a transformer of the size we have in mind. It takes about
a minute, connects to nothing and writes no files. See docs/search-training.md.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one process per core instead

import argparse
import platform
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

sys.path.insert(0, str(Path(__file__).parents[1]))

from brawlin import league
from brawlin.ahead import LookAhead
from brawlin.game import Game
from brawlin.learned import TRAINED, LearnedPolicy, options, shipped

EVERY = 100  # decisions of a game for each one that is searched
WIDTH, LAYERS, HEADS, TOKENS = 320, 8, 8, 48  # of the transformer; about 10M parameters
BATCHES = 256, 1024, 4096
WORLDS, LEARNERS = 4, 5  # as the report's first stage, and seats that learn


class Watched(LearnedPolicy):
    """The trained player, which sometimes stops to time a search."""

    def __init__(self, cards, rng, notes):
        super().__init__(cards, rng, shipped(TRAINED))
        self.notes, self.search = notes, LookAhead(cards, rng)
        self.follower_time, self.follower_moves = 0.0, 0
        follow = self.search.follower.choose

        def timed(state, moves):
            start = perf_counter()
            move = follow(state, moves)
            self.follower_time += perf_counter() - start
            self.follower_moves += 1
            return move

        self.search.follower.choose = timed

    def choose(self, state, moves):
        notes = self.notes
        notes["decisions"] += 1
        if notes["decisions"] % EVERY == 0:
            search, start = self.search, perf_counter()
            search._played = dict(self._played)
            found = options(state, moves, self)
            for option in found:
                search.value(state, option, random.Random(self.rng.getrandbits(64)))
            notes["options"].append(len(found))
            notes["searching"] += perf_counter() - start
        return super().choose(state, moves)


def one(seed: int) -> dict:
    """A game, and what the searches in it took."""
    stock, fights = league._tables[1:]
    cards = stock.catalog
    rng = random.Random(f"bench {seed}")
    notes = {"decisions": 0, "options": [], "searching": 0.0}
    players = [Watched(cards, random.Random(rng.random()), notes) for _ in range(8)]
    start = perf_counter()
    Game(stock, fights, players, rng).play()
    notes["game"] = perf_counter() - start - notes["searching"]
    notes["network"] = sum(player.follower_time for player in players)
    notes["moves"] = sum(player.follower_moves for player in players)
    return notes


def engine(cards: str, workers: int, games: int) -> None:
    with ProcessPoolExecutor(
        workers, initializer=league._prepare, initargs=(cards,)
    ) as pool:
        found = list(pool.map(one, range(games)))
    lines = sum(sum(note["options"]) for note in found)
    searching = sum(note["searching"] for note in found)
    network = sum(note["network"] for note in found)
    game = mean(note["game"] for note in found)
    decisions = mean(note["decisions"] for note in found)
    choices = mean(count for note in found for count in note["options"])
    left = sum(note["moves"] for note in found) / lines
    engine_only = (searching - network) / lines
    each = engine_only * choices * WORLDS
    hours = 1_000_000 * each / workers / 3600
    needed = 1_000_000 / (decisions / 8 * LEARNERS)
    print(f"\n{games} games of the trained player, {workers} at once")
    print(f"  a game        {game:.1f} s of one core, {decisions:.0f} decisions")
    print(f"  all workers   {60 * workers / game:.0f} games a minute, without search")
    print(f"  options       {choices:.1f} per decision")
    print(f"  one line      {1000 * searching / lines:.1f} ms: one option, played on to")
    print(f"                the next round, {left:.1f} more moves")
    print(f"    the engine  {1000 * engine_only:.1f} ms, the rest is the small network")
    print(f"  a search      {1000 * each:.0f} ms of engine for {WORLDS} worlds")
    print(f"  1M searches   {hours:.1f} hours with all workers,")
    print(f"                from {needed:,.0f} games with {LEARNERS} learning seats")


def network() -> None:
    try:
        import torch
    except ImportError:
        print("\nNo PyTorch, so no transformer was timed")
        return
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    print(f"\nPyTorch {torch.__version__}, {'with' if cuda else 'without'} a GPU")
    if cuda:
        for n in range(torch.cuda.device_count()):
            card = torch.cuda.get_device_properties(n)
            print(f"  GPU {n}         {card.name}, {card.total_memory / 2**30:.0f} GB")
    layer = torch.nn.TransformerEncoderLayer(
        WIDTH, HEADS, 4 * WIDTH, 0.0, batch_first=True, norm_first=True
    )
    net = torch.nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)
    net = net.to(device)
    size = sum(weights.numel() for weights in net.parameters())
    print(f"  transformer   {size / 1e6:.1f}M parameters, {TOKENS} tokens")
    kind = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float32
    smaller = kind != torch.float32
    optimizer = torch.optim.Adam(net.parameters())

    def timed(work) -> float:
        work()  # the first time is slower
        start, count = perf_counter(), 0
        while count < 3 or perf_counter() - start < 1.0:
            work()
            if cuda:
                torch.cuda.synchronize()
            count += 1
        return (perf_counter() - start) / count

    for batch in BATCHES if cuda else (32,):
        tokens = torch.randn(batch, TOKENS, WIDTH, device=device)

        def play():
            with torch.inference_mode(), torch.autocast(device.type, kind, smaller):
                net(tokens)

        def learn():
            optimizer.zero_grad()
            with torch.autocast(device.type, kind, smaller):
                loss = net(tokens).square().mean()
            loss.backward()
            optimizer.step()

        try:
            net.eval()
            playing = batch / timed(play)
            net.train()
            learning = batch / timed(learn)
        except torch.cuda.OutOfMemoryError:
            print(f"  batch {batch:<7} does not fit")
            break
        print(f"  batch {batch:<7} {playing:,.0f} states/s, {learning:,.0f} when learning")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cards", help="cards.json, as made by the cards command")
    cores = os.cpu_count() or 2
    parser.add_argument("--workers", type=int, default=max(1, cores - 2))
    parser.add_argument("--games", type=int, help="two for each worker, if not given")
    args = parser.parse_args()
    print(f"{platform.system()}, Python {platform.python_version()}, {cores} threads")
    engine(args.cards, args.workers, args.games or 2 * args.workers)
    network()


if __name__ == "__main__":
    main()
