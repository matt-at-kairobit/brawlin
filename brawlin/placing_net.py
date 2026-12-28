"""The network that places characters: it learned from fights what each arrangement is
worth, scores all of them and takes the best. See placing.py and docs/placing.md.

    placer = Placer.new(engine)
    placer.learn(lessons, steps)
    placer.best(player, things)       # who stands in each slot, or -1

A small transformer reads the characters, the hero and the treasures. For every character
it says what it would bring to each slot. An arrangement is the sum of what everyone
brings, which a second, much smaller network turns into a score. So the reading is done
once, and the thousands of arrangements cost little. Needs torch.
"""

from dataclasses import asdict
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .fast import Engine
from .placing import SLOTS, Lessons
from .tokens import AT, KINDS, PLAYER, THING, facts
from .value import Network, Size

SMALL = Size(width=128, layers=3, heads=4)
BRINGS = 64  # numbers that a character brings to a slot
AT_ONCE = 32  # boards whose arrangements are all scored together
ROWS = range(4), range(4, SLOTS)
BOARD = KINDS.index("board")


def arrangements(count: int) -> np.ndarray:
    """All ways to place this many characters."""
    filled = np.array(list(permutations(range(SLOTS), count)), int)
    found = np.full((len(filled), SLOTS), -1)
    np.put_along_axis(found, filled, np.arange(count)[None], axis=1)
    return found


class Ways:
    """All arrangements of so many characters, and the ways to fill each row."""

    def __init__(self, count: int, device="cpu"):
        layouts = arrangements(count)
        self.layouts = torch.tensor(layouts, device=device)
        self.halves = []
        for slots in ROWS:
            part = np.where(layouts < 0, SLOTS, layouts)[:, slots]
            who, at = np.unique(part, axis=0, return_inverse=True)
            found = (torch.tensor(n.astype(np.int64), device=device) for n in (who, at.ravel()))
            self.halves.append((slots, *found))


class PlacingNetwork(Network):
    def __init__(self, known, size: Size = SMALL):
        super().__init__(known, size)
        del self.places
        self.brings = nn.Linear(size.width, SLOTS * BRINGS)
        self.direct = nn.Linear(size.width, SLOTS)
        self.whole = nn.Sequential(
            nn.Linear(BRINGS, BRINGS), nn.GELU(), nn.Linear(BRINGS, 1)
        )

    def read(self, player: torch.Tensor, things: torch.Tensor) -> tuple:
        """What each character would bring to each slot, with nobody as the last one."""
        empty = things[..., AT["card"]] == 0
        rows = self.table(player, things)
        mask = torch.cat([empty.new_zeros(len(empty), 1), empty], dim=1)
        rows = self.layers(rows, src_key_padding_mask=mask)[:, 1 : SLOTS + 1]
        here = (things[:, :SLOTS, AT["kind"]] == BOARD) & ~empty[:, :SLOTS]
        rows = rows * here[..., None]
        brings = self.brings(rows).unflatten(-1, (SLOTS, BRINGS)) * here[..., None, None]
        direct = self.direct(rows) * here[..., None]
        none = brings.new_zeros(len(brings), 1, SLOTS, BRINGS)
        return torch.cat([brings, none], 1), torch.cat([direct, none[..., 0]], 1)

    def score(self, read: tuple, layouts: torch.Tensor) -> torch.Tensor:
        """Of some arrangements for each board. Only differences on a board count."""
        brings, direct = read
        who = torch.where(layouts < 0, SLOTS, layouts)
        board = torch.arange(len(who), device=who.device)[:, None, None]
        slot = torch.arange(SLOTS, device=who.device)[None, None]
        whole = brings[board, who, slot].sum(2)
        return self.whole(whole)[..., 0] + direct[board, who, slot].sum(2)


    def score_all(self, read: tuple, ways: "Ways") -> torch.Tensor:
        """The same for each board, of all arrangements. The first layer is applied before
        adding up, and each half of the board is added up once for all that share it."""
        brings, direct = read
        first, bend, last = self.whole
        brings = nn.functional.linear(brings, first.weight)
        whole, more = first.bias, 0
        for slots, who, at in ways.halves:
            here = torch.arange(len(slots), device=who.device) + slots[0]
            whole = whole + brings[:, who, here].sum(2)[:, at]
            more = more + direct[:, who, here].sum(2)[:, at]
        return last(bend(whole))[..., 0] + more


class Placer:
    def __init__(self, network: PlacingNetwork, cards: list[int], device="cpu"):
        self.network, self.cards = network.to(device), cards
        self.device = torch.device(device)
        self.about = {"boards": 0, "steps": 0, "seconds": 0.0}
        self.all = {n: Ways(n, device) for n in range(SLOTS + 1)}

    @classmethod
    def new(cls, engine: Engine, size: Size = SMALL, device="cpu") -> "Placer":
        torch.manual_seed(0)
        return cls(PlacingNetwork(facts(engine), size), list(engine.catalog), device)

    @classmethod
    def load(cls, path: str | Path, engine: Engine, device="cpu") -> "Placer":
        kept = torch.load(path, map_location="cpu", weights_only=True)
        if kept["cards"] != list(engine.catalog) or kept["layout"] != _layout():
            raise ValueError("this network learned with other cards or tokens")
        placer = cls.new(engine, Size(**kept["size"]), device)
        placer.network.load_state_dict(kept["network"])
        placer.about = kept["about"]
        return placer

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        spare = path.with_name(path.name + ".new")
        kept = {
            "size": asdict(self.network.size), "cards": self.cards, "about": self.about,
            "layout": _layout(), "network": self.network.state_dict(),
        }  # fmt: skip
        torch.save(kept, spare)
        spare.replace(path)

    def _tensor(self, row: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(row, np.int64)).to(self.device)

    def scores(self, lessons: Lessons) -> torch.Tensor:
        read = self.network.read(self._tensor(lessons.player), self._tensor(lessons.things))
        return self.network.score(read, self._tensor(lessons.layouts))

    def loss(self, lessons: Lessons) -> torch.Tensor:
        """How far it is off, about differences between arrangements of a board."""
        worth = torch.from_numpy(lessons.worth).to(self.device)
        scores = self.scores(lessons)
        off = scores - scores.mean(1, keepdim=True) - worth + worth.mean(1, keepdim=True)
        return off.square().mean()

    def learn(self, lessons: Lessons, steps: torch.optim.Optimizer) -> float:
        self.network.train()
        steps.zero_grad(set_to_none=True)
        loss = self.loss(lessons)
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
        steps.step()
        return loss.item()

    @torch.inference_mode()
    def ranked(self, player: np.ndarray, things: np.ndarray, count: int = 1) -> np.ndarray:
        """The best arrangements of one board, the best first."""
        self.network.eval()
        units = int(((things[:SLOTS, 0] == BOARD) & (things[:SLOTS, 1] > 0)).sum())
        read = self.network.read(self._tensor(player[None]), self._tensor(things[None]))
        layouts = self.all[units].layouts
        scores = self.network.score_all(read, self.all[units])[0]
        return layouts[scores.topk(min(count, len(layouts))).indices].cpu().numpy()

    @torch.inference_mode()
    def choose(self, players: np.ndarray, things: np.ndarray) -> np.ndarray:
        """The best arrangement of each of many boards."""
        self.network.eval()
        here = (things[:, :SLOTS, 0] == BOARD) & (things[:, :SLOTS, 1] > 0)
        units, found = here.sum(1), np.empty((len(players), SLOTS), np.int64)
        brings, direct = self.network.read(self._tensor(players), self._tensor(things))
        for count in np.unique(units):
            same, ways = np.flatnonzero(units == count), self.all[int(count)]
            for start in range(0, len(same), AT_ONCE):
                part = same[start : start + AT_ONCE]
                scores = self.network.score_all((brings[part], direct[part]), ways)
                found[part] = ways.layouts[scores.argmax(1)].cpu().numpy()
        return found

    def best(self, player: np.ndarray, things: np.ndarray) -> np.ndarray:
        return self.ranked(player, things)[0]


def _layout() -> list:
    return [list(PLAYER), list(THING), list(KINDS)]
