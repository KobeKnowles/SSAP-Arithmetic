"""The assessment checks: does testing learn, carry memory between problems, or run under the
wrong settings or step limit?

The subject is a model, one loaded collection and the workspace assessment's settings for it
(`AssessmentCheckSettings`); a run's guards build it on the smallest validation set
(study/run.py).

Each check runs the real workspace assessment (evaluate/assessment.py) on a model made afresh from
its component entry, and reads what it leaves: each item's record, written to a temporary store,
and the model's exported state. A model may be watched through `Watched`, which passes everything
through and notes each learning operation called on it and, for a model with submodules, the ones
in training mode each time it is told it is evaluating.

- **no-learning-in-assessment** tests the model on the collection in one lane, and on the last
  item alone on a copy restored to where the model started, and compares the two exported states,
  whole. STM and every buffer are in the state, so acting alone changes it; what the copy lacks is
  what earlier items left.
- **order-independence** tests the model, in one lane and each time from one exported state, on
  the collection in order, reversed, and on each item alone, and compares every item's record:
  each step's executed action and the model's step report, and how it ended. One lane, since in
  many lanes a small collection gives every item a lane of its own; records, since a model that
  never submits measures the same whatever it carries.
- **assessment-settings** reads every record's workspace settings, observations and teacher.
- **assessment-budget**, the step-limit check, works out each item's limit, the ceiling of k x
  its T_teach, as an exact fraction, and compares it with the limit its workspace gave.

The task is found by the manifest's MODULE:NAME, never imported here: diagnostics may not import
bundles.
"""

import asyncio
import json
import math
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from ssapling.core import ComponentSpec, load_config, setting
from ssapling.data import Drawn, Record, RecordStore
from ssapling.evaluate import AssessmentResults
from ssapling.models import registry as models

from ssap_arithmetic.data.access import AccessLog
from ssap_arithmetic.data.build import MANIFEST
from ssap_arithmetic.data.collections import Loaded, load
from ssap_arithmetic.evaluate import WorkspaceAssessment
from ssap_arithmetic.tasks import load_task

from ..registry import REGISTRY
from ..reports import Report, Table

__all__ = [
    "AssessmentCheckSettings",
    "AssessmentSubject",
    "Through",
    "Watched",
    "differing_step",
]

SHOWN = 10  # rows of evidence; the finding counts them all
LABEL = "diagnose assessment"  # whose openings the subject's access log records
CONTROL = "control"
"""The wrapper's field naming who controls the next step (environments/wrapper.py): testing never
runs the wrapper, so no observation may hold it."""


@dataclass(frozen=True)
class AssessmentCheckSettings:
    """A model, the collection to assess it on, and the assessment's settings."""

    model: dict[str, Any] = setting(
        description="The model, as SSAPling's component entry {name, settings} in its models "
        "registry, such as {name: agent, settings: {...}}, registered before the subject is made."
    )
    root: str = setting(description="The collections directory; its baseline part is read.")
    task: str = setting(
        description="The task's name in the manifest, such as addition; the manifest names its "
        "MODULE:NAME."
    )
    condition: str = setting(description="The condition the collection is loaded for: 5x5 U1.")
    collection: str = setting(description="The collection assessed, such as in-range.")
    assessment: str = setting(
        description="A file of workspace assessments keyed by collection, such as "
        "configs/shared/testing.yaml; the collection's entry is run."
    )
    times_teacher_steps: float = setting(
        gt=0,
        description="k: every item's step limit must be the ceiling of k x its T_teach (the "
        "paper's: 1.5).",
    )


class AssessmentSubject:
    """A model to assess (made afresh by `model()`), its collection, and the workspace assessment
    that `assess` runs.

    Attributes:
        task: The task, from the manifest.
        loaded: The collection, loaded for the condition from the baseline part. `assess` serves
            its items through a copy, so its own access log, removed once read, isn't written
            again.
        settings: The workspace assessment's settings: the file's entry for the collection.
        items: The collection's items, in order.

    Raises:
        ConfigError: The model entry is invalid.
    """

    def __init__(self, config: AssessmentCheckSettings) -> None:
        self.config = config
        self._model = ComponentSpec.from_mapping(config.model, path="model")
        root = Path(config.root)
        manifest = json.loads((root / "baseline" / MANIFEST).read_text(encoding="utf-8"))
        self.task = load_task(manifest["tasks"][config.task]["task"])
        with _scratch() as folder:  # its access log, removed once the collection is read
            self.loaded = load(root, "baseline", config.task, self.task, config.condition,
                               purpose=None, log=AccessLog(folder / "access.jsonl"), label=LABEL,
                               collections=[config.collection])  # fmt: skip
            self.items: tuple[Drawn, ...] = self.loaded.get(config.collection, purpose="evaluation")
        self.settings: dict[str, Any] = dict(load_config(config.assessment)[config.collection])

    def model(self) -> Any:
        """A fresh model, as its entry makes it."""
        return models.create(self._model.name, dict(self._model.settings or {}))

    def assess(
        self, model: Any, items: Sequence[Drawn] | None = None, *, lanes: int | None = None
    ) -> tuple[AssessmentResults, list[Record]]:
        """The workspace assessment of `items` (by default the collection, in order) on `model`,
        with the settings' lanes or `lanes`, and each item's record, in the items' order. Its
        access log and records are kept in a temporary folder, removed afterwards."""
        settings = self.settings if lanes is None else {**self.settings, "lanes": lanes}
        with _scratch() as folder:
            served = self._serving(self.items if items is None else items, folder / "access.jsonl")
            store = RecordStore(folder / "records")
            assessment = WorkspaceAssessment(settings, collections=served, task=self.task,
                                             store=store)  # fmt: skip
            results = asyncio.run(assessment.run(model, run_id="diagnose", seed=0))
            records = [store.read(result.record_id) for result in results.instances]
        return results, records

    def _serving(self, items: Sequence[Drawn], log: Path) -> Loaded:
        """The loaded collection, serving
        `items` under the collection's name, its openings logged to `log`."""
        loaded = self.loaded
        return Loaded(
            self.task,
            source_name=self.config.task,
            unreserved={self.config.collection: tuple(items)},
            log=AccessLog(log),
            store=loaded.store,
            label=LABEL,
            condition=loaded.condition,
            manifest=loaded.manifest,
            workspace=loaded.workspace,
            groupings=loaded.groupings,
        )


@contextmanager
def _scratch() -> Iterator[Path]:
    """A temporary folder, removed afterwards."""
    with tempfile.TemporaryDirectory(prefix="ssap-assessment-check-") as folder:
        yield Path(folder)


class Through:
    """A model, with everything not overridden passed through to it."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class Watched(Through):
    """A model passed through, noting each learning operation called on it (`learned`) and, for a
    model with submodules, the names of those in training mode each time `set_evaluating(True)`
    returns (`training`), and how many times it was told (`told`)."""

    def __init__(self, inner: Any) -> None:
        super().__init__(inner)
        self.learned: list[str] = []
        self.training: list[str] = []
        self.told = 0

    def __getattr__(self, name: str) -> Any:
        found = getattr(self.inner, name)
        if name == "learn":
            return self._learn(found)
        if name == "set_evaluating":
            return self._set_evaluating(found)
        return found

    def _learn(self, learn: Callable[..., Any]) -> Callable[..., Any]:
        def noted(operation: str, **payload: Any) -> Any:
            self.learned.append(operation)
            return learn(operation, **payload)

        return noted

    def _set_evaluating(self, set_evaluating: Callable[[bool], Any]) -> Callable[[bool], Any]:
        def noted(evaluating: bool) -> Any:
            result = set_evaluating(evaluating)
            if evaluating:
                self.told += 1
                self.training += [name for name in training_modules(self.inner)
                                  if name not in self.training]  # fmt: skip
            return result

        return noted


def training_modules(model: Any) -> list[str]:
    """The names of a model's submodules in training mode; none for a model without them."""
    named = getattr(model, "named_modules", None)
    if not callable(named):
        return []
    return [name or "(the whole model)" for name, module in named() if module.training]


def differing_step(one: Record, other: Record) -> int | None:
    """The first step at which two records of one item differ, in an executed action or the
    model's step report, or the end of the shorter if only their lengths or ends differ; None if
    they are the same."""
    ours, theirs = _steps(one), _steps(other)
    for index, (mine, yours) in enumerate(zip(ours, theirs, strict=False)):
        if mine != yours:
            return index
    assert one.summary is not None
    assert other.summary is not None
    if len(ours) != len(theirs) or one.summary.status != other.summary.status:
        return min(len(ours), len(theirs))
    return None


def _steps(record: Record) -> list[tuple[Any, Any]]:
    return [(step.executed_actions, step.diagnostics) for step in record.steps]


@REGISTRY.subject("assessment", settings=AssessmentCheckSettings)
def assessment(config: AssessmentCheckSettings) -> AssessmentSubject:
    """A model, the collection loaded for the condition, and the workspace assessment for it."""
    return AssessmentSubject(config)


@REGISTRY.check("no-learning-in-assessment", subject="assessment")
def no_learning_in_assessment(subject: AssessmentSubject) -> Report:
    """Does testing leave the model's whole exported state as its last item alone would, with no
    learning operation called?"""
    model = subject.model()
    start = model.export_state()
    watched = Watched(model)
    subject.assess(watched, lanes=1)
    twin = subject.model()
    twin.restore_state(start)
    subject.assess(twin, subject.items[-1:], lanes=1)
    count, last = len(subject.items), subject.items[-1].instance.id
    if watched.learned:
        called = ", ".join(dict.fromkeys(watched.learned))
        return Report.problem(f"The assessment called learning operations on the model: {called}.")
    changed = differences(twin.export_state(), model.export_state())
    if changed:
        keys = ", ".join(dict.fromkeys(_top(path) for path in changed))
        return Report.problem(
            f"After assessing {count} items, the model's state differs from its state after "
            f"{last} alone in {keys}: an earlier item left a trace.",
            [Table(("where",), tuple((path,) for path in changed[:SHOWN]))],
        )
    return Report.ok(
        f"After assessing {count} items in one lane, the model's whole exported state is what "
        f"{last} alone leaves, and no learning operation was called."
    )


@REGISTRY.check("order-independence", subject="assessment")
def order_independence(subject: AssessmentSubject) -> Report:
    """Is every item's attempt identical with the collection in order, reversed, and each item
    assessed alone?"""
    start = subject.model().export_state()

    def attempts(items: Sequence[Drawn]) -> dict[str, Record]:
        model = subject.model()
        model.restore_state(start)
        _, records = subject.assess(model, items, lanes=1)
        return {record.header.instance_id: record for record in records}

    items = subject.items
    alone: dict[str, Record] = {}
    for item in items:
        alone |= attempts((item,))
    differing = []
    for run, records in (("in order", attempts(items)), ("reversed", attempts(items[::-1]))):
        for item in items:
            name = item.instance.id
            step = differing_step(records[name], alone[name])
            if step is not None:
                differing.append((name, run, step))
    if differing:
        name, run, step = differing[0]
        return Report.problem(
            f"{len(differing)} attempts differ from the same item's attempt alone; the first, "
            f"{name} {run}, at step {step}.",
            [Table(("item", "run", "first step that differs"), tuple(differing[:SHOWN]))],
        )
    return Report.ok(
        f"All {len(items)} items' attempts were identical in order, reversed and alone, in one "
        "lane."
    )


@REGISTRY.check("assessment-settings", subject="assessment")
def assessment_settings(subject: AssessmentSubject) -> Report:
    """Does every test's workspace end on Submit, with no control field in any observation and no
    teacher?"""
    _, records = subject.assess(subject.model())
    wrong: list[tuple[str, str, str]] = []
    for record in records:
        name, reset = record.header.instance_id, record.header.reset
        assert reset is not None
        end = reset.info["environment"]["end"]
        if end != "submit":
            wrong.append((name, "end", f"{end}, not submit"))
        seen = [reset.observations]
        seen += [step.transition.observations for step in record.steps if step.transition]
        controlled = [n for n, each in enumerate(seen) if any(CONTROL in o for o in each.values())]
        if controlled:
            wrong.append((name, CONTROL, f"a field in observation {controlled[0]}"))
        responses = sum(len(step.teacher_responses) for step in record.steps)
        if record.header.teacher_placement is not None or responses:
            wrong.append((name, "teacher", f"took part, with {responses} responses"))
    if wrong:
        name, setting_name, found = wrong[0]
        return Report.problem(
            f"{len(wrong)} problems in {len(records)} records; the first, {name}'s "
            f"{setting_name}: {found}.",
            [Table(("item", "what", "found"), tuple(wrong[:SHOWN]))],
        )
    return Report.ok(
        f"All {len(records)} workspaces ended on Submit, with no {CONTROL} field in any "
        "observation and no teacher."
    )


@REGISTRY.check("assessment-budget", subject="assessment")
def assessment_budget(subject: AssessmentSubject) -> Report:
    """Does every item get the ceiling of k x T_teach steps for its own T_teach, k as the
    settings give?"""
    k = Fraction(str(subject.config.times_teacher_steps))  # as written: 1.5 is 3/2
    _, records = subject.assess(subject.model())
    wrong = []
    for record in records:
        assert record.header.reset is not None
        info = record.header.reset.info
        t_teach = info["inputs"].get("t_teach")
        wanted = None if t_teach is None else math.ceil(k * t_teach)
        if info["budget"] != wanted:
            wrong.append((record.header.instance_id, t_teach, wanted, info["budget"]))
    if wrong:
        name, t_teach, wanted, got = wrong[0]
        return Report.problem(
            f"{len(wrong)} of {len(records)} items got the wrong step limit; the first, {name}, "
            f"got {got} steps, not {wanted}, for T_teach {t_teach} (k = {k}).",
            [Table(("item", "T_teach", "limit wanted", "limit given"), tuple(wrong[:SHOWN]))],
        )
    return Report.ok(f"All {len(records)} items got the ceiling of {k} x their own T_teach steps.")


def differences(one: Any, other: Any, path: str = "") -> list[str]:
    """Where two exported states differ, as paths such as `table` or `lanes[0][1].cards`: into
    mappings by key and sequences by position; array-likes (tensors) by their values."""
    if isinstance(one, Mapping) and isinstance(other, Mapping):
        found = []
        for key in dict.fromkeys([*one, *other]):
            where = f"{path}.{key}" if path else str(key)
            if key not in one or key not in other:
                found.append(where)
            else:
                found += differences(one[key], other[key], where)
        return found
    if isinstance(one, list | tuple) and isinstance(other, list | tuple):
        if len(one) != len(other):
            return [path]
        pairs = enumerate(zip(one, other, strict=True))
        return [d for n, (mine, yours) in pairs for d in differences(mine, yours, f"{path}[{n}]")]
    if hasattr(one, "tolist") and hasattr(other, "tolist"):
        return [] if one.tolist() == other.tolist() else [path]
    return [] if bool(one == other) else [path]


def _top(path: str) -> str:
    """The top-level key of a path from `differences`."""
    return path.split(".")[0].split("[")[0]
