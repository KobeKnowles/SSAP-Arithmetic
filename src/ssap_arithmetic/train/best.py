"""Best checkpoints and restores: the stages `track_best` and `restore_best`.

**`track_best`** runs after an assessment. It reads the value it selects on, `ROLE.NAME`: the
aggregate NAME that SSAPling's assess stage publishes for the assessment ROLE. It keeps the best
so far under its `name`, so each unit of a curriculum has its own. Only a strictly higher value
improves on it, so a tie keeps the earlier checkpoint, and None (an undefined aggregate) never
does. On an improvement it takes a snapshot:

- the model's exported state, and the exposure record's;
- the state of a component in the `buffer` role, when the run has one (the paper's runs don't);
- a mark in the cost ledger, where a restore will say the run went back to;

saved as the store document `best/<name>/<stage>` (write-once, as every SSAPling document is). It
publishes `{"value": the best, "since": evaluations since it improved, "snapshot": the
document}`; SSAPling's checkpoints save published values, so a resumed run keeps its best.

**`restore_best`** puts the snapshot's model, exposure record and any buffer back, and tells
the ledger (`restored(mark)`). Nothing else moves: not the counters, which number the training
stream's draws, so the stream is never rewound; not the ledger's total, nor the loss log, nor the
published values. Ledgers are never restored.

Before the run, `track_best` refuses an aggregate that no assessment of the run publishes.
"""

from dataclasses import dataclass
from typing import Any

from ssapling.core import Execution, setting
from ssapling.train import RunContext

__all__ = ["RestoreBest", "RestoreBestSettings", "TrackBest", "TrackBestSettings"]


@dataclass(frozen=True)
class TrackBestSettings:
    """Settings for the track_best stage."""

    aggregate: str = setting(
        min_length=1,
        description=(
            "The value selected on, ROLE.NAME: the aggregate NAME that the assessment ROLE "
            "publishes, such as validation.exact_equal."
        ),
    )
    name: str = setting(
        "best",
        min_length=1,
        description="The name the best is published under; each unit of a curriculum has its own.",
    )
    exposure: str = setting("exposure", min_length=1, description="The exposure record's role.")
    ledger: str = setting("ledger", min_length=1, description="The cost ledger's role.")
    buffer: str = setting(
        "buffer",
        min_length=1,
        description="The buffer's role, snapshotted when the run has one.",
    )

    def validate(self) -> None:
        role, _, name = self.aggregate.partition(".")
        if not role or not name:
            raise ValueError(
                "aggregate is ROLE.NAME, an assessment's aggregate such as "
                f"validation.exact_equal; got {self.aggregate!r}"
            )


class TrackBest:
    """Keeps the best snapshot for a validation aggregate (module docstring)."""

    Settings = TrackBestSettings

    def __init__(self, config: TrackBestSettings) -> None:
        self.config = config
        self.role = config.aggregate.partition(".")[0]
        self.requires = ("model", "store", config.exposure, config.ledger)
        self.reads = (self.role,)
        self.publishes = (config.name,)

    def check(self, context: RunContext) -> None:
        if self.role not in context.components:
            raise ValueError(
                f"the aggregate {self.config.aggregate!r} needs the assessment {self.role!r}, "
                "which the run does not have"
            )

    async def run(self, context: RunContext) -> None:
        value = context.read(self.config.aggregate)
        published = context.values.get(self.config.name)
        if published is None:
            best: dict[str, Any] = {"value": None, "since": 0, "snapshot": None}
        else:
            best = dict(published.value)
        if value is not None and (best["value"] is None or value > best["value"]):
            name = context.output_name(f"best/{self.config.name}/{context.counters['stages']}")
            context.components["store"].save_document(name, await self._snapshot(context, value))
            best = {"value": value, "since": 0, "snapshot": name}
        else:
            best["since"] += 1
        context.publish(self.config.name, best)

    async def _snapshot(self, context: RunContext, value: float) -> dict[str, Any]:
        """What a snapshot holds."""
        parts = context.components
        snapshot = {
            "aggregate": self.config.aggregate,
            "value": value,
            "model": await Execution().call(parts["model"].export_state),
            "exposure": parts[self.config.exposure].export_state(),
            "mark": parts[self.config.ledger].mark(),
        }
        if self.config.buffer in parts:
            snapshot["buffer"] = parts[self.config.buffer].export_state()
        return snapshot


@dataclass(frozen=True)
class RestoreBestSettings:
    """Settings for the restore_best stage."""

    name: str = setting(
        "best",
        min_length=1,
        description="The best to restore: the name track_best publishes it under.",
    )
    exposure: str = setting("exposure", min_length=1, description="The exposure record's role.")
    ledger: str = setting("ledger", min_length=1, description="The cost ledger's role.")
    buffer: str = setting(
        "buffer",
        min_length=1,
        description="The buffer's role, restored when the snapshot holds it.",
    )


class RestoreBest:
    """Restores the best snapshot of a name (module docstring)."""

    Settings = RestoreBestSettings

    def __init__(self, config: RestoreBestSettings) -> None:
        self.config = config
        self.requires = ("model", "store", config.exposure, config.ledger)
        self.reads = (config.name,)

    async def run(self, context: RunContext) -> None:
        """Put the snapshot back.

        Raises:
            LookupError: No evaluation has given the best a value, so there is no snapshot; it
                names the best.
        """
        best = context.read(self.config.name)
        if best["snapshot"] is None:
            raise LookupError(
                f"{self.config.name!r} has no snapshot to restore: no evaluation has given it a "
                "value yet"
            )
        await self._put_back(context, context.components["store"].load_document(best["snapshot"]))

    async def _put_back(self, context: RunContext, snapshot: dict[str, Any]) -> None:
        """Restore the model, the exposure record and any buffer, and tell the ledger."""
        parts = context.components
        await Execution().call(parts["model"].restore_state, snapshot["model"])
        parts[self.config.exposure].restore_state(snapshot["exposure"])
        if "buffer" in snapshot:
            parts[self.config.buffer].restore_state(snapshot["buffer"])
        parts[self.config.ledger].restored(snapshot["mark"])
