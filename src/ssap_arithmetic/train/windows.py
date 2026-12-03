"""Windowed imitation: the stage `learn_from_windows`, its cut and its carry.

**`learn_from_windows`** is live full imitation on windows of the teacher's demonstrations. It
draws whole blocks, ceil(`problems` / `block`) x `block` problems, from the training stream under
the mix, numbered from the run's episodes counter, as `learn_from_teacher` draws (so a restore
never replays a discarded problem, and the stream rejects reserved sources itself). The teacher
demonstrates each, in worker processes, and each demonstration becomes training-view items. Then,
block by block:

1. **cut** each demonstration into windows (`cut`): the first window ends at a step drawn
   uniformly from 1 to `window` (W), each later window holds the next W steps, so every step is
   in exactly one window. Problem n's draw is seeded from `offsets_seed` and n alone. With
   `burn_in`, each window is preceded by up to that many earlier steps of its problem, marked
   unsupervised: they are computed and carry gradient, but no target;
2. **shuffle** the block's windows together with the windows carried from the block before,
   seeded from `order_seed` and the block's first draw alone;
3. **learn**: every `batch_size` windows are one batch and one update,
   `learn("learn_from_batch", batch=...)` of what the collator makes of the batch's windows
   (each window a sequence of its own, so a model runs it from its initial memory), or of their
   items, in order, without a collator;
4. **carry** the windows left over, fewer than a batch, to the next block (`WindowCarry`).

**Whole episodes**. With `window: null` nothing is cut: each demonstration is one sequence.
With `shuffle: false` the block's sequences keep their order, those carried first, then the
block's in draw order. So whole episodes are this stage with both, batches of 32, and count
problems by block as windows do.

Both draws are pure functions of their seed and a draw number, so the cut and the order depend
on nothing else: not the workers, the run's root seed, or what ran before.

**Costs.** When a block is drawn, the ledger gains its `problems` and `generated_steps`, every
supervised step of its demonstrations (training problems and supervised steps: what was drawn
from the training stream, whichever update later learns from each step), and `workspace_steps`,
those of them whose target is a workspace action, not a NoOp. Each update adds `updates` (1) and
`trained_steps`: the model's own count when its statistics give one, else every step of the
batch's windows, burn-in steps included (the paper's processed steps). The loss log gains each
update's statistics, with the record id of each of its windows. After a block, its problems are
presented to the exposure record, once each, and the counters gain its episodes and steps.

**A refused update** (as `learn_from_teacher`'s): when the model refuses an update because its
loss isn't finite, the stage publishes `divergence` and ends at once, without raising. The block
stays drawn and costed, so none of its problems is drawn again; its windows not yet learned from
are dropped, and its problems aren't presented (training ends there). The refused batch's steps
were computed, so they are costed as `trained_steps`, with no update: a run that diverges at its
first update doesn't cost zero.

**The carry** is a component, so SSAPling's checkpoints save it and a resumed run goes on with
the same windows; `restore_best` leaves it alone, as it leaves the counters, since it follows the
training stream, not the model.
"""

import asyncio
import dataclasses
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ssapling.core import setting
from ssapling.models import supports
from ssapling.train import RunContext

from ssap_arithmetic.data.demonstrations import live
from ssap_arithmetic.data.plan import derived
from ssap_arithmetic.models.training_view import Item, training_items, workspace_steps

from .stages import (
    Share,
    _check_bands,
    _check_mix,
    _learned,
    _take,
    episode_items,
    episode_payload,
)

__all__ = ["LearnFromWindows", "LearnFromWindowsSettings", "WindowCarry", "cut"]


def cut(episode: Sequence[Item], *, window: int, burn_in: int, first_end: int) -> list[list[Item]]:
    """`episode` as windows (module docstring): the steps before `first_end`, then every `window`
    steps, the last what is left; each window preceded by up to `burn_in` earlier steps, marked
    unsupervised. `first_end` is from 1 to `window`."""
    starts = [0, *range(first_end, len(episode), window)]
    ends = [*starts[1:], len(episode)]
    windows = []
    for start, end in zip(starts, ends, strict=True):
        earlier = episode[max(0, start - burn_in) : start]
        burn = [dataclasses.replace(item, supervised=False) for item in earlier]
        windows.append([*burn, *episode[start:end]])
    return windows


class WindowCarry:
    """The windows a block left over, fewer than a batch, for the next block (module
    docstring)."""

    def __init__(self) -> None:
        self._windows: list[list[Item]] = []

    def windows(self) -> list[list[Item]]:
        """The windows held, in order."""
        return [list(window) for window in self._windows]

    def take(self) -> list[list[Item]]:
        """The windows held, which it no longer holds."""
        taken, self._windows = self._windows, []
        return taken

    def hold(self, windows: Sequence[Sequence[Item]]) -> None:
        """Hold `windows`, in place of any held."""
        self._windows = [list(window) for window in windows]

    def export_state(self) -> dict[str, Any]:
        """The windows, as plain data."""
        return {"windows": [episode_payload(window) for window in self._windows]}

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Return to what `export_state` saved."""
        self._windows = [episode_items(window) for window in state["windows"]]


@dataclass(frozen=True)
class LearnFromWindowsSettings:
    """Settings for the learn_from_windows stage."""

    problems: int = setting(
        ge=1, description="The fewest problems to draw and learn from, in whole blocks."
    )
    block: int = setting(
        ge=1, description="Problems drawn at a time; a block's windows are shuffled together."
    )
    window: int | None = setting(
        ge=1,
        description="W: the most supervised steps in a window. None: each demonstration whole.",
    )
    batch_size: int = setting(ge=1, description="Windows per batch: one update each.")
    offsets_seed: int = setting(description="Seeds each problem's first window's end.")
    order_seed: int = setting(description="Seeds each block's shuffle of its windows.")
    mix: list[Share] = setting(
        min_length=1, description="The bands drawn from, each with its share; they sum to 1."
    )
    task: str = setting(
        min_length=1, description="The task as MODULE:NAME, which the workers import."
    )
    condition: dict[str, Any] = setting(
        description=(
            "The workspace settings the teacher demonstrates under, its step limit included."
        )
    )
    teacher: dict[str, Any] = setting(description="The teacher's settings.")
    burn_in: int = setting(
        0,
        ge=0,
        description="Earlier steps of its problem before each window, computed without targets.",
    )
    shuffle: bool = setting(
        True,
        description=(
            "Whether a block's windows are shuffled together. False: those carried, then the "
            "block's in draw order."
        ),
    )
    workers: int = setting(
        0, ge=0, description="Worker processes that make the demonstrations; 0 makes them here."
    )
    stream: str = setting("stream", min_length=1, description="The training stream's role.")
    bands: str = setting(
        "bands", min_length=1, description="The role of the stream's bands, by name."
    )
    carry: str = setting("carry", min_length=1, description="The window carry's role.")
    exposure: str = setting("exposure", min_length=1, description="The exposure record's role.")
    ledger: str = setting("ledger", min_length=1, description="The cost ledger's role.")
    losses: str = setting("losses", min_length=1, description="The loss log's role.")
    collator: str | None = setting(
        None,
        description=(
            "The role of a collator, which turns a batch's windows into the model's batch, each "
            "window a sequence. None: the batch is their items, in order."
        ),
    )

    def validate(self) -> None:
        _check_mix(self.mix)
        if self.window is None and self.burn_in:
            raise ValueError(
                f"burn_in is {self.burn_in}, and with no window a demonstration is whole: it "
                "has no earlier steps to put before it"
            )


class LearnFromWindows:
    """Live full imitation on windows (module docstring)."""

    Settings = LearnFromWindowsSettings

    def __init__(self, config: LearnFromWindowsSettings) -> None:
        self.config = config
        roles = (
            config.stream,
            config.bands,
            config.carry,
            config.exposure,
            config.ledger,
            config.losses,
        )
        self.requires = ("model", *roles, *([config.collator] if config.collator else []))
        self.publishes = ("learn_from_batch", "divergence")

    def check(self, context: RunContext) -> None:
        model = context.components["model"]
        if not supports(model, "learn_from_batch"):
            raise ValueError(f"the model, {type(model).__name__}, has no 'learn_from_batch'")
        _check_bands(context.components[self.config.bands], self.config.mix)

    async def run(self, context: RunContext) -> None:
        config, parts = self.config, context.components
        stream = parts[config.stream]
        mix = tuple((parts[config.bands][share.band], share.share) for share in config.mix)
        first = context.counters["episodes"]
        count = math.ceil(config.problems / config.block) * config.block  # whole blocks
        drawn = [stream.draw(n, mix) for n in range(first, first + count)]
        made = live(
            [instance.inputs for instance in drawn],
            task=config.task,
            condition=config.condition,
            teacher=config.teacher,
            workers=config.workers,
            then=training_items,
        )
        for start in range(0, count, config.block):
            instances = drawn[start : start + config.block]
            # In a thread, as learn_from_teacher takes its pools: an in-process demonstration
            # runs its own event loop. With workers, they make the next block meanwhile.
            episodes = await asyncio.to_thread(_take, made, len(instances))
            if not await self._learn_block(context, instances, episodes):
                await asyncio.to_thread(made.close)  # diverged: its workers shut down unused
                return
        await asyncio.to_thread(_take, made, 1)  # the end of `made`, so its workers shut down

    async def _learn_block(
        self, context: RunContext, instances: Sequence[Any], episodes: Sequence[list[Item]]
    ) -> bool:
        """Learn one block (module docstring, 1 to 4), then present its problems. False if an
        update was refused (diverged): nothing more is learned."""
        config, parts = self.config, context.components
        first = context.counters["episodes"]  # the block's first draw
        windows = parts[config.carry].take()
        for number, episode in enumerate(episodes, start=first):
            if config.window is None:  # whole: one sequence, nothing drawn
                windows.append(list(episode))
                continue
            end = random.Random(derived(config.offsets_seed, f"problem/{number}")).randrange(
                1, config.window + 1
            )
            windows += cut(episode, window=config.window, burn_in=config.burn_in, first_end=end)
        if config.shuffle:
            random.Random(derived(config.order_seed, f"block/{first}")).shuffle(windows)
        supervised = sum(item.supervised for episode in episodes for item in episode)
        parts[config.ledger].add(
            problems=len(episodes),
            generated_steps=supervised,
            workspace_steps=sum(workspace_steps(episode) for episode in episodes),
        )
        context.counters["episodes"] += len(episodes)
        context.counters["steps"] += sum(len(episode) for episode in episodes)
        whole = len(windows) - len(windows) % config.batch_size
        for start in range(0, whole, config.batch_size):
            if not await self._learn_batch(context, windows[start : start + config.batch_size]):
                return False
        parts[config.carry].hold(windows[whole:])
        for instance in instances:
            parts[config.exposure].present(instance)
        return True

    async def _learn_batch(self, context: RunContext, batch: list[list[Item]]) -> bool:
        """One update, published, costed and logged; False if the model refused it."""
        parts = context.components
        items = [item for window in batch for item in window]
        given = items if self.config.collator is None else parts[self.config.collator](batch)
        stats = await _learned(context, "learn_from_batch", given)
        if stats is None:  # refused: its steps were computed, and no update taken
            parts[self.config.ledger].add(trained_steps=len(items))
            return False
        parts[self.config.ledger].add(
            trained_steps=stats.get("trained_steps", len(items)), updates=1
        )
        records = [window[0].record_id for window in batch]
        parts[self.config.losses].add(context.counters["updates"], stats, records)
        return True
