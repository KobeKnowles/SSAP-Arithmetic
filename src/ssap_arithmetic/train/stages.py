"""Live imitation and the validation loss: the stages `learn_from_teacher` and
`monitoring_loss`, and `length_batches`. Every update has b episodes: a call spends whole
batches, and the curriculum controller counts what it spent.

**`learn_from_teacher`** is live full imitation. It draws whole batches, ceil(`problems` /
`batch_size`) x `batch_size` problems, from the training stream under the mix, numbered from the
run's episodes counter, so a restore (which leaves the counter alone) never replays a discarded
problem; the stream rejects reserved sources itself. The teacher demonstrates each, in worker
processes (`data.demonstrations.live`), and each demonstration becomes training-view items.
Every `batch_size * pool` problems, in draw order, are a pool (the last shorter, a multiple of
`batch_size`), grouped into batches of similar lengths by `length_batches`, seeded from the
stream's seed and the pool's first draw: so the batches depend only on these, never on the
workers or the run's seed. For each batch, one update:

- `learn("learn_from_batch", batch=...)`: the batch's items, in order, or, given a collator, what
  it makes of the batch's episodes; the statistics are published as `learn_from_batch`, as
  SSAPling's learning stages publish theirs;
- the cost ledger gains `problems`, `generated_steps` (the batch's supervised steps),
  `workspace_steps` (those whose target is a workspace action, not a NoOp), `trained_steps`
  (the model's own count when its statistics give one, else every supervised step) and
  `updates` (1), so every update is counted;
- the loss log gains the statistics, with the update's number and the batch's record ids.

After a pool, its problems are presented to the exposure record, once each, and the counters
gain its episodes and steps.

**A refused update**: when the model refuses an update because its loss isn't finite
(FloatingPointError), the stage publishes `divergence`, the updates taken before it and the
model's message, and ends at once, without raising, so the curriculum controller can end the
unit as diverged. The refused update is neither logged nor presented, nor costed as an update;
its problems stay counted, so none is drawn again, and its new problems and their supervised
steps are costed as `problems` and `generated_steps` (training problems and supervised steps:
they were drawn from the training stream).

**`monitoring_loss`** publishes the model's `evaluate_loss` of every validation demonstration,
as one batch, with the model set evaluating, so it learns nothing and changes nothing.
"""

import asyncio
import dataclasses
import itertools
import math
import random
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ssapling.core import Execution, setting
from ssapling.models import supports
from ssapling.train import RunContext, learn

from ssap_arithmetic.data.demonstrations import live
from ssap_arithmetic.data.plan import derived
from ssap_arithmetic.models.training_view import (
    Item,
    training_items,
    workspace_steps,
)
from ssap_arithmetic.models.vocabulary import ActionTarget

__all__ = [
    "LearnFromTeacher",
    "LearnFromTeacherSettings",
    "MonitoringLoss",
    "MonitoringLossSettings",
    "Share",
    "episode_items",
    "episode_payload",
    "length_batches",
]

_TOLERANCE = 1e-9  # how far a mix's shares may sum from 1


def length_batches[E: Sequence[Any]](
    episodes: Sequence[E], batch_size: int, seed: int
) -> list[list[E]]:
    """`episodes` in batches of `batch_size`, each a run of the length-sorted order (so an episode
    is padded only to others of about its length), every episode in exactly one; the batches'
    order shuffled with `seed`, so training never goes shortest first."""
    order = sorted(range(len(episodes)), key=lambda index: len(episodes[index]))
    grouped = [
        [episodes[index] for index in order[start : start + batch_size]]
        for start in range(0, len(order), batch_size)
    ]
    random.Random(seed).shuffle(grouped)
    return grouped


def _take(items: Iterator[Any], n: int) -> list[Any]:
    """The next `n` of `items`, or fewer at their end."""
    return list(itertools.islice(items, n))


@dataclass(frozen=True)
class Share:
    """One band of a mix, and its share of the draws."""

    band: str = setting(min_length=1, description="The band, by its name in the bands component.")
    share: float = setting(gt=0, le=1, description="Its share of the draws.")


@dataclass(frozen=True)
class LearnFromTeacherSettings:
    """Settings for the learn_from_teacher stage."""

    problems: int = setting(
        ge=1, description="The fewest problems to draw and learn from, in whole batches."
    )
    batch_size: int = setting(ge=1, description="Problems per batch: one update each.")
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
    pool: int = setting(
        1, ge=1, description="Batches' worth of problems grouped by length before batching."
    )
    workers: int = setting(
        0, ge=0, description="Worker processes that make the demonstrations; 0 makes them here."
    )
    stream: str = setting("stream", min_length=1, description="The training stream's role.")
    bands: str = setting(
        "bands", min_length=1, description="The role of the stream's bands, by name."
    )
    exposure: str = setting("exposure", min_length=1, description="The exposure record's role.")
    ledger: str = setting("ledger", min_length=1, description="The cost ledger's role.")
    losses: str = setting("losses", min_length=1, description="The loss log's role.")
    collator: str | None = setting(
        None,
        description=(
            "The role of a collator, which turns a batch's episodes into the model's batch. "
            "None: the batch is its episodes' items, in order."
        ),
    )

    def validate(self) -> None:
        _check_mix(self.mix)


class LearnFromTeacher:
    """Live full imitation (module docstring)."""

    Settings = LearnFromTeacherSettings

    def __init__(self, config: LearnFromTeacherSettings) -> None:
        self.config = config
        roles = (config.stream, config.bands, config.exposure, config.ledger, config.losses)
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
        count = math.ceil(config.problems / config.batch_size) * config.batch_size  # whole batches
        drawn = [stream.draw(n, mix) for n in range(first, first + count)]
        made = live(
            [instance.inputs for instance in drawn],
            task=config.task,
            condition=config.condition,
            teacher=config.teacher,
            workers=config.workers,
            then=training_items,
        )
        size = config.batch_size * config.pool
        for start in range(0, count, size):
            instances = drawn[start : start + size]
            # In a thread: an in-process demonstration runs its own event loop (asyncio.run), so
            # it can't run in the run's. With workers, they make the next pool meanwhile.
            episodes = await asyncio.to_thread(_take, made, len(instances))
            pool = list(zip(instances, episodes, strict=True))
            if not await self._learn_pool(context, pool, stream.seed):
                await asyncio.to_thread(made.close)  # diverged: its workers shut down unused
                return
        await asyncio.to_thread(_take, made, 1)  # the end of `made`, so its workers shut down

    async def _learn_pool(
        self, context: RunContext, pool: list[tuple[Any, list[Item]]], seed: int
    ) -> bool:
        """Learn one pool, batch by batch; then present the problems learned from and count the
        pool's. False if an update was refused (diverged): no later batch is learned."""
        episodes = [episode for _, episode in pool]
        first = context.counters["episodes"]  # the pool's first draw
        order = derived(seed, f"batches/{first}")
        learned: list[list[Item]] = []
        for batch in length_batches(episodes, self.config.batch_size, order):
            if not await self._learn_batch(context, batch):
                break
            learned += batch
        exposure = context.components[self.config.exposure]
        for instance, episode in pool:
            if any(episode is done for done in learned):
                exposure.present(instance)
        context.counters["episodes"] += len(pool)
        context.counters["steps"] += sum(len(episode) for episode in episodes)
        return len(learned) == len(episodes)

    async def _learn_batch(self, context: RunContext, batch: list[list[Item]]) -> bool:
        """One update, published, costed and logged; False if the model refused it."""
        parts = context.components
        items = [item for episode in batch for item in episode]
        given = items if self.config.collator is None else parts[self.config.collator](batch)
        stats = await _learned(context, "learn_from_batch", given)
        supervised = sum(item.supervised for item in items)
        drawn = {
            "problems": len(batch),
            "generated_steps": supervised,
            "workspace_steps": workspace_steps(items),
        }
        if stats is None:  # refused: its problems are still the run's cost
            parts[self.config.ledger].add(**drawn)
            return False
        parts[self.config.ledger].add(
            **drawn,
            trained_steps=stats.get("trained_steps", supervised),
            updates=1,
        )
        records = [episode[0].record_id for episode in batch]
        parts[self.config.losses].add(context.counters["updates"], stats, records)
        return True


async def _learned(context: RunContext, operation: str, batch: Any) -> dict[str, Any] | None:
    """SSAPling's `learn` of `batch`: its statistics, or None if the model refused the update
    because its loss isn't finite, `divergence` then published."""
    try:
        return dict(await learn(context, operation, batch=batch) or {})
    except FloatingPointError as error:
        context.publish(
            "divergence", {"updates": context.counters["updates"], "message": str(error)}
        )
        return None


@dataclass(frozen=True)
class MonitoringLossSettings:
    """Settings for the monitoring_loss stage."""

    demonstrations: str = setting(
        "monitoring_demonstrations",
        min_length=1,
        description="The role of the validation demonstrations: episodes of training-view items.",
    )
    collator: str | None = setting(
        None,
        description=(
            "The role of a collator, which turns the episodes into the model's batch. None: the "
            "batch is their items, in order."
        ),
    )


class MonitoringLoss:
    """The teacher-forced loss on the validation demonstrations (module docstring)."""

    Settings = MonitoringLossSettings

    def __init__(self, config: MonitoringLossSettings) -> None:
        self.config = config
        collator = [config.collator] if config.collator else []
        self.requires = ("model", config.demonstrations, *collator)
        self.publishes = ("monitoring_loss",)

    def check(self, context: RunContext) -> None:
        model = context.components["model"]
        if not callable(getattr(model, "evaluate_loss", None)):
            raise ValueError(
                f"the model, {type(model).__name__}, has no evaluate_loss, which monitoring_loss "
                "calls"
            )

    async def run(self, context: RunContext) -> None:
        parts = context.components
        model, episodes = parts["model"], list(parts[self.config.demonstrations])
        if self.config.collator is None:
            batch: Any = [item for episode in episodes for item in episode]
        else:
            batch = parts[self.config.collator](episodes)
        call = Execution().call
        await call(model.set_evaluating, True)
        try:
            losses = dict(await call(model.evaluate_loss, batch))
        finally:
            await call(model.set_evaluating, False)
        context.publish("monitoring_loss", losses)


def episode_payload(items: Sequence[Item]) -> list[dict[str, Any]]:
    """An episode's items as plain data, as the window carry saves them (`episode_items`
    inverts)."""
    return [dataclasses.asdict(item) for item in items]


def episode_items(payload: Sequence[Mapping[str, Any]]) -> list[Item]:
    """The items `episode_payload` gave `payload` from."""
    return [Item(**{**fields, "action": ActionTarget(**fields["action"])}) for fields in payload]


def _check_mix(mix: Sequence[Share]) -> None:
    total = sum(share.share for share in mix)
    if abs(total - 1) > _TOLERANCE:
        raise ValueError(f"mix: the shares sum to 1; these sum to {total:g}")


def _check_bands(bands: Mapping[str, Any], mix: Sequence[Share]) -> None:
    missing = [share.band for share in mix if share.band not in bands]
    if missing:
        raise ValueError(
            f"mix: no band {', '.join(missing)}; the bands are {', '.join(map(str, bands))}"
        )
