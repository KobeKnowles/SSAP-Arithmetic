"""The training stream: fresh problems that never draw a reserved source.

Draw n is a pure function of the stream's seed, n and the mix, so the stream holds no position: a
restore can't rewind it, and a resumed run asks for draw n again. Each draw:
1. picks a band by the mix's weights (a probability per draw);
2. picks a cell of the band uniformly;
3. draws operands uniformly at the cell, through the task's uniform sampler.

A reserved source, in either operand order (a source key sorts them), is redrawn at the same
cell: after any rejection, the selected length pair is kept. SSAPling's `remainder` would redraw
the length pair too, so the stream rejects by itself.

An unreserved band (the shortest problems, which training may draw) holds its items instead of
cells. As the whole mix (the first stage of D1, the staged curriculum) it draws them in seeded
shuffled passes: draw n gives item n mod N of the (n div N)-th shuffle of its N items. In a mix
with other bands, each of its draws is one of its items, uniformly, with replacement. Its items
are never in the membership, so nothing is rejected.

The stream draws problems, never trajectories: demonstrations of its draws are made live, or
stored (data/demonstrations.py).
"""

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ssapling.tasks import Instance

from .membership import Reserved
from .plan import SamplingTask, cell_label, derived, seed_label

__all__ = ["Band", "Mix", "TrainingStream", "band_mix"]


@dataclass(frozen=True)
class Band:
    """A band of the stream: cells to draw at, or, for an unreserved collection, its items."""

    name: str
    cells: tuple[Mapping[str, Any], ...] = ()
    items: tuple[Instance, ...] = ()


Mix = tuple[tuple[Band, float], ...]  # each band and its weight; the weights sum to 1


class TrainingStream:
    """Draws problems for training from a task, rejecting reserved sources at the same cell.

    Args:
        task: The task drawn from.
        reserved: The membership: which sources are held out.
        seed: The stream's own seed (a sub-seed of the run's).
        redraw_limit: Draws a cell may reject before the stream fails.
    """

    def __init__(
        self, task: SamplingTask, *, reserved: Reserved, seed: int, redraw_limit: int = 1000
    ) -> None:
        self.task = task
        self.reserved = reserved
        self.seed = seed
        self.redraw_limit = redraw_limit

    def draw(self, n: int, mix: Mix) -> Instance:
        """Draw n under `mix`.

        Raises:
            LookupError: A cell gave no unreserved source within the redraw limit; the message
                names the cell.
        """
        rng = random.Random(derived(self.seed, f"draw/{n}"))
        band = _pick(mix, rng.random())
        if band.items:
            if len(mix) == 1:
                return _passes(band, self.seed, n)
            return band.items[rng.randrange(len(band.items))]
        cell = band.cells[rng.randrange(len(band.cells))]
        sampler = self.task.sampler("uniform", dict(cell))
        for _ in range(self.redraw_limit):
            instance = sampler.draw(seed=rng.getrandbits(63)).instance
            if self._allowed(instance):
                return instance
        raise LookupError(
            f"band {band.name}, cell {cell_label(cell)}: no unreserved source in "
            f"{self.redraw_limit} draws"
        )

    def _allowed(self, instance: Instance) -> bool:
        return instance.problem_key not in self.reserved


def band_mix(current: Band, earlier: Sequence[Band], *, current_share: float) -> Mix:
    """D1's mix: the current band its share, the rest split evenly among the earlier bands and
    the shortest problems (as `earlier` lists them)."""
    if not earlier:
        return ((current, 1.0),)
    rest = (1.0 - current_share) / len(earlier)
    return ((current, current_share), *((band, rest) for band in earlier))


def _pick(mix: Mix, u: float) -> Band:
    total = 0.0
    for band, weight in mix:
        total += weight
        if u < total:
            return band
    return mix[-1][0]  # u within rounding of 1


def _passes(band: Band, seed: int, n: int) -> Instance:
    size = len(band.items)
    order = list(range(size))
    random.Random(derived(seed, f"{seed_label(band.name)}/pass/{n // size}")).shuffle(order)
    return band.items[order[n % size]]
