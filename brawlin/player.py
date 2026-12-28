"""The large network that plays: it sees every single thing on the table, and gives a
chance to every option and to every final place.

    player = Player.load("data/player.pt", engine, "cuda:0")
    chances = player.decide(decisions)       # a row of chances for each decision
    values = player.values(positions)        # as a Judge of value.py

It is the value network with a token for each option, which looks at the table while the
table does not look back. So it judges a position the same way whatever may be done in it,
and starts from a trained value network with all that knows. Needs torch.
See docs/player.md.
"""

import numpy as np
import torch
from torch import nn

from .learned import KINDS
from .self_play import Decisions
from .value import BATCH, PARTS, PLACES, Judge, Network, padded

VALUE = 0.5  # how much the places count against the choices, in learning


class PlayerNetwork(Network):
    def __init__(self, known, size):
        super().__init__(known, size)
        width = size.width
        self.way = nn.Embedding(len(KINDS), width)
        self.about = nn.Linear(width, width, bias=False)  # the card
        self.onto = nn.Linear(width, width, bias=False)  # and its target
        self.score = nn.Linear(width, 1)
        nn.init.normal_(self.way.weight, std=0.02)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def decide(
        self, player: torch.Tensor, things: torch.Tensor, empty: torch.Tensor,
        options: torch.Tensor, none: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """Scores for the options and for the places. `none` marks the rows of `options`
        that only fill up."""
        with torch.autocast(player.device.type, enabled=False):
            table = self.table(player, things)
            # The first row is the player: an option about no card gets nothing of it.
            cards = torch.cat([torch.zeros_like(table[:, :1]), table[:, 1:]], dim=1)
            wide = cards.shape[-1]
            places = (options[..., n, None].expand(-1, -1, wide) for n in (1, 2))
            card, target = (cards.gather(1, place) for place in places)
            tokens = self.way(options[..., 0]) + self.about(card) + self.onto(target)
            row = torch.cat([table, tokens], dim=1)
        first = empty.new_zeros(len(empty), 1)
        hidden = torch.cat([first, empty, none], dim=1)
        count, long = table.shape[1], row.shape[1]
        apart = torch.zeros(long, long, dtype=torch.bool, device=row.device)
        apart[:count, count:] = True
        row = self.layers(row, mask=apart, src_key_padding_mask=hidden)
        scores = self.score(row[:, count:])[..., 0].float()
        return scores.masked_fill(none, -torch.inf), self.places(row[:, 0]).float()


def filled(decisions: Decisions, device="cpu") -> tuple[torch.Tensor, ...]:
    """What `PlayerNetwork.decide` takes, and the chances to learn."""
    counts = decisions.counts
    full = np.arange(counts.max()) < counts[:, None]
    options = np.zeros((*full.shape, 3), np.int64)
    options[full] = decisions.options
    chances = np.zeros(full.shape, np.float32)
    chances[full] = decisions.chances
    rest = (
        torch.from_numpy(row).to(device, non_blocking=True)
        for row in (options, ~full, chances)
    )
    return *padded(decisions.positions, device), *rest


class Player(Judge):
    """A Judge that also plays."""

    kind = PlayerNetwork

    @classmethod
    def after(cls, judge: Judge, engine, device="cpu") -> "Player":
        """Starts with what a value network knows."""
        player = cls.new(engine, judge.network.size, device)
        kept = judge.network.state_dict()
        missing = player.network.load_state_dict(kept, strict=False)
        if missing.unexpected_keys:
            raise ValueError(f"not a value network: {missing.unexpected_keys}")
        return player

    @torch.inference_mode()
    def decide(self, decisions: Decisions) -> list[np.ndarray]:
        """The chances of the options, for each decision."""
        out = np.empty(len(decisions.options), np.float32)
        ends = np.cumsum(decisions.counts)
        sizes = decisions.positions.counts + decisions.counts
        self.network.eval()
        for part in _parts(np.argsort(sizes, kind="stable")):
            some = decisions.take(part)
            *inputs, _ = filled(some, self.device)
            with self._half():
                scores, _ = self.network.decide(*inputs)
            chances = scores.softmax(-1).cpu().numpy()
            for row, n in zip(chances, part, strict=True):
                out[ends[n] - decisions.counts[n] : ends[n]] = row[: decisions.counts[n]]
        return np.split(out, ends[:-1])

    def study(self, decisions: Decisions, steps: torch.optim.Optimizer) -> dict:
        """One step. Returns how surprising the choices and the places were; what cannot
        be helped of the first, as the choices are chances, does not count. A decision
        without chances teaches only its place, and one with place 0 only its choice."""
        self.network.train()
        steps.zero_grad(set_to_none=True)
        total = torch.zeros(3, device=self.device)
        starts = np.cumsum(decisions.counts) - decisions.counts
        chose = int((np.add.reduceat(decisions.chances, starts) > 0).sum())
        ended = int((decisions.positions.places > 0).sum())
        sizes = decisions.positions.counts + decisions.counts
        for part in np.array_split(np.argsort(sizes), PARTS):
            if not len(part):
                continue
            some = decisions.take(part)
            *inputs, wanted = filled(some, self.device)
            places = some.positions.places.astype(np.int64) - 1
            places = torch.from_numpy(places).to(self.device)
            with self._half():
                scores, ends = self.network.decide(*inputs)
            logs = scores.log_softmax(-1).masked_fill(inputs[-1], 0.0)
            choices = -(wanted * logs).sum()
            value = nn.functional.cross_entropy(
                ends, places, ignore_index=-1, reduction="sum"
            )
            loss = choices / max(chose, 1) + VALUE * value / max(ended, 1)
            loss.backward()
            least = -torch.special.xlogy(wanted, wanted).sum()
            total += torch.stack([choices.detach(), value.detach(), least])
        nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
        steps.step()
        choices, value, least = total.tolist()
        return {
            "choices": (choices - least) / chose if chose else float("nan"),
            "places": value / ended if ended else float("nan"),
        }


def _parts(order: np.ndarray) -> list[np.ndarray]:
    return [order[n : n + BATCH] for n in range(0, len(order), BATCH)]
