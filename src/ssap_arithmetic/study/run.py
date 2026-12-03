"""The paper's run function.

`paper_run(settings)` is the launcher's run function for the paper's design, its settings
`run.yaml`'s:

    launch(design.yaml, paper_run(load_config("configs/baseline/run.yaml")), ledger=..., ...)

For one run (an operation, a protocol, an utterance condition and a view; run k) it builds, from
the paper's files, the operation's task, the condition its view and utterances name ("5x5" and
"U1" give "5x5 U1"), the operation's collections loaded for that condition from the run's part
(its round's draw: `baseline` unless `part` names another, such as `redesign`; its stream rejects
that part's sources and the first holdout's), the training bands and stream, the exposure record,
the cost ledger, the loss log, the validation assessments, the final tests, the model, and the
curriculum controller with the protocol, its training stages given the run's own values. Then,
through SSAPling's Runner, writing to a record store at the output, its controller decides:

1. `diagnose`: the guards that need nothing from training (protected-sources,
   no-learning-in-assessment, order-independence), so a guard's problem stops the run before
   any training;
2. the curriculum controller's decisions, until training ends with the last unit's best
   restored: the selected agent; then a `checkpoint`, so a run stopped in its final tests resumes
   at them, never training again;
3. `final_assessments`: each of `finals` on the selected agent, saved as `results/final-<name>`,
   and the cost ledger's `costs`, the documents the per-run records read; then, with
   `double_limit`, `double_limit_assessments` (the paper's check on the step limit: every problem
   without a submission is run again for three times the teacher's steps): the problems of each
   named final whose attempt reached its step limit are tested again under the longer limit,
   saved as `results/double-limit-<name>`, and the document `double-limit` says how many of each
   final were;
4. `diagnose`: collection-access, over the run's access log, every opening included;

then it stops, saving `stages`, the curriculum's outcome of each unit, for the per-run records;
and the run function returns the curriculum's `ending`, with the run's `resources`: each session
saves its own as `resources/<k>` when it ends, an interrupted one too (the device, the model's
GPU's name or cpu; the wall-clock seconds of the Runner's run; the peak memory allocated on the
GPU, None on the CPU), and the ending's are every session's: the devices in order, the seconds
summed, the largest peak. The ledger keeps them for the per-run records. A configuration's
learning rate is its configuration file's, which the design gives the run
(`Run.learning_rate`); a run without one (the search's) keeps the model's own or its `levels`'
rate. An output that already holds a run is resumed from its last checkpoint (SSAPling's
`Runner.resume`), so training that stopped goes on as if it hadn't.

**The machine** (`paper_run`'s `device` and `workers`). The model runs on its `device` setting's
device, by default PyTorch's CUDA device when there is one, else the CPU; given a device, the
run's model and its guards' models are built on it, and the `model` document keeps the settings
without it, so the agent is rebuilt anywhere. Given workers, they replace the settings'
`workers`, the processes that make demonstrations: the demonstrations, made in order, are the
same.

**The design's other factors.** Beyond the operation, the protocol, the utterances and the view,
a run's configuration may hold:

- `batches`, the batch construction: `batches`' entry for the level (a training stage and its
  settings) takes the place of every `learn_from_teacher` training of the protocol. A
  `learn_from_windows` stage is given the `window_offsets` and `batch_order` sub-seeds, and the
  run a window carry (train/windows.py);
- any factor `levels` maps: the level's model settings go into the model's (the paper's
  `latents`; the search's learning rate, width and working-memory blocks).

A factor that is none of these is refused, so no level is silently ignored. `limit`, when given,
is the curriculum's (the search's 60,000 problems), and `monitor_also` adds roles to every unit's
validation (the search scores D1, the staged curriculum, on the whole validation set); neither is
set in the paper's own run settings.

**Stored parameters** (the paper's checks on reporting choices: each run of the main
configuration stores a checkpoint at every validation). A run whose configuration, as its factor
identifiers "protocol utterances view latents batches" (`CONFIGURATION_KEY`), is one of
`parameters.configurations` runs with the curriculum's `store` on: every validation leaves a
`parameters/<stage>` document. `test-stored-checkpoints`
(src/ssap_arithmetic/study/stored_checkpoints.py) tests them after training.

Seeds: the Runner's root seed is the run's; the training stream's is the `training_stream`
sub-seed; each model setting in `model.seeds` is its sub-seed. The model is named by its entry in
SSAPling's models registry; the run saves the `model` document, naming its class, so the holdout
test can rebuild it. A model that brings PyTorch in is checkpointed with the `torch` codec.
"""

import asyncio
import dataclasses
import importlib.util
import json
import sys
import time
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ssapling.core import load_config, setting, validate_settings
from ssapling.data import RecordStore, collators
from ssapling.evaluate import assessments, save_results
from ssapling.models import registry
from ssapling.train import RunContext, Runner
from ssapling.train import stages as stage_registry

from ssap_arithmetic.data.access import AccessLog
from ssap_arithmetic.data.collections import Loaded, load
from ssap_arithmetic.data.exposure import Exposure
from ssap_arithmetic.data.membership import reserved
from ssap_arithmetic.data.stream import Band, TrainingStream
from ssap_arithmetic.evidence.design import Run
from ssap_arithmetic.evidence.launcher import ending
from ssap_arithmetic.models.checkpoints import MODEL, is_run
from ssap_arithmetic.study.sets.expand import training_bands
from ssap_arithmetic.tasks import load_task
from ssap_arithmetic.train.curriculum import CurriculumController
from ssap_arithmetic.train.ledgers import CostLedger, LossLog
from ssap_arithmetic.train.windows import WindowCarry

__all__ = [
    "SETTINGS",
    "Again",
    "DoubleLimitAssessments",
    "FinalAssessments",
    "PaperRun",
    "Parts",
    "RunController",
    "RunSettings",
    "paper_run",
    "register_components",
]

SETTINGS = Path("configs/baseline/run.yaml")
GUARD_ASSESSMENT = Path("configs/shared/validation.yaml")
GUARD_COLLECTION = "validation-L2"  # the validation set's smallest band, 10 items (L = 2)
BANDS = "ssap_arithmetic.study.sets.expand:training_bands"
ASSESSMENT_STEP_LIMIT = 1.5  # a test's step limit: 1.5 times the teacher's steps
BEFORE = ("protected-sources", "no-learning-in-assessment", "order-independence")
AFTER = ("collection-access",)
WINDOW_SEEDS = {"offsets_seed": "window_offsets", "order_seed": "batch_order"}
FACTORS = ("operation", "protocol", "utterances", "view", "batches")  # read by name; and `levels`
CONFIGURATION_KEY = ("protocol", "utterances", "view", "latents", "batches")  # see `parameters`
_NEVER = 10**12  # the Runner's stop: the run controller stops the run itself
_CHECKPOINT = {"stage": "checkpoint", "settings": {}}  # at training's end, before the tests
_STAGES = "stages"  # the document of each unit's outcome


# Settings


@dataclass(frozen=True)
class ModelEntry:
    """The model: its registry entry, and what the run adds to its settings."""

    name: str = setting(min_length=1, description="Its name in SSAPling's models registry.")
    settings: dict[str, Any] = setting(default_factory=dict, description="Its settings.")
    condition: list[str] = setting(
        default_factory=list,
        description="Workspace settings copied into its settings (those the condition has).",
    )
    seeds: dict[str, str] = setting(
        default_factory=dict, description="Each of its settings set by a sub-seed, by name."
    )


@dataclass(frozen=True)
class CollatorEntry:
    """A collator, which turns a batch's episodes into the model's batch."""

    name: str = setting(min_length=1, description="Its name in SSAPling's collators registry.")
    settings: dict[str, Any] = setting(default_factory=dict, description="Its settings.")
    condition: list[str] = setting(
        default_factory=list,
        description="Workspace settings copied into its settings (those the condition has).",
    )


@dataclass(frozen=True)
class StoredParameters:
    """The stored parameters, for the checks on reporting choices."""

    finals: list[str] = setting(
        min_length=1,
        description="The tests each stored set is tested on (test-stored-checkpoints).",
    )
    configurations: list[str] = setting(
        default_factory=list,
        description=(
            "The configurations whose runs store their parameters at every validation, each "
            "as its factor identifiers, 'protocol utterances view latents batches'."
        ),
    )
    where: dict[str, Any] = setting(
        default_factory=dict,
        description="Only the problems with these descriptors, such as {group: uniform}.",
    )


@dataclass(frozen=True)
class DoubleLimit:
    """The longer step limit: the finals whose problems that reached the step limit are run
    again."""

    finals: list[str] = setting(min_length=1, description="The finals, by name.")
    step_limit: dict[str, int | float] = setting(
        description="The step limit they are run again under, such as {times_teacher_steps: 3}."
    )


@dataclass(frozen=True)
class RunSettings:
    """The paper's run settings (run.yaml): what a run needs beyond what its design gives."""

    model: ModelEntry = setting(description="The model.")
    batch_size: int = setting(ge=1, description="Problems per update: learn_from_teacher's.")
    draws: int = setting(ge=1, description="protected-sources: the stream's draws it tests.")
    protocols: str = setting(min_length=1, description="The protocols file.")
    validation: str = setting(min_length=1, description="The validation assessments' file.")
    finals: dict[str, str] = setting(
        min_length=1,
        description="Each final test: the file holding its settings, keyed by its name.",
    )
    guards: str = setting(min_length=1, description="The guards file, as configs/guards.yaml.")
    collections: str = setting(min_length=1, description="The collections directory.")
    specification: str = setting(min_length=1, description="The collection specification.")
    part: str = setting(
        "baseline",
        min_length=1,
        description=(
            "The round's part a run loads its collections from and whose sources, with the "
            "first holdout's, its stream rejects: its round's draw."
        ),
    )
    collator: CollatorEntry | None = setting(None, description="A collator, or None.")
    workers: int = setting(0, ge=0, description="Processes that make demonstrations.")
    operand_digits: tuple[int, int] | None = setting(
        None, description="The fewest and most digits of an operand trained on; None: all."
    )
    batches: dict[str, dict[str, Any]] = setting(
        default_factory=dict,
        description=(
            "Each level of the design's `batches` factor: the training stage, {stage, "
            "settings}, that takes the place of the protocol's learn_from_teacher trainings."
        ),
    )
    levels: dict[str, dict[str, dict[str, Any]]] = setting(
        default_factory=dict,
        description="Other design factors' levels as model settings: {factor: {level: {...}}}.",
    )
    limit: int | None = setting(
        None, ge=1, description="The curriculum's limit on the run's training problems, or None."
    )
    monitor_also: list[str] = setting(
        default_factory=list,
        description="Validation roles every unit is validated on besides its own, after them.",
    )
    parameters: StoredParameters | None = setting(
        None, description="The stored parameters, or None: no run stores any."
    )
    double_limit: DoubleLimit | None = setting(
        None, description="The longer step limit, or None: nothing is run again."
    )


# The run


@dataclass
class Parts:
    """What one run is built from."""

    components: dict[str, Any]
    controller: "RunController"
    model_document: dict[str, Any]
    codec: str


class PaperRun:
    """The paper's run function (module docstring): `run(planned, sub_seeds, output)`, on
    `device` (None: the model's own) with `workers` (None: the settings').

    Raises:
        ConfigError: Invalid settings.
    """

    def __init__(
        self,
        settings: RunSettings | Mapping[str, Any],
        *,
        device: str | None = None,
        workers: int | None = None,
    ) -> None:
        self.settings = validate_settings(RunSettings, settings)
        if workers is not None:
            self.settings = dataclasses.replace(self.settings, workers=workers)
        self.device = device

    def __call__(self, planned: Run, sub_seeds: Mapping[str, int], output: Path) -> dict[str, Any]:
        """Train the run into `output`, or resume it there; the ledger's ending.

        Raises:
            ValueError: The paper's files lack the run's operation, protocol or condition;
                a guard the run can't build; a sub-seed the design doesn't give.
            GuardError: A guard says problem.
        """
        output = Path(output)
        parts = self.parts(planned, sub_seeds, output)
        store = RecordStore(output, codec=parts.codec)
        if MODEL not in store.document_names():
            store.save_document(MODEL, parts.model_document)
        if is_run(output):
            runner = Runner.resume(store, components=parts.components, controller=parts.controller)
        else:  # the controller offers its entries, which the runner checks before the run
            runner = Runner(
                {"stop": {"stages": _NEVER}},
                parts.components,
                seed=planned.seed,
                output=store,
                controller=parts.controller,
            )
        gpu = _gpu(parts.components[MODEL])
        started = time.monotonic()
        try:
            context = asyncio.run(runner.run())
        finally:  # each session's resources, an interrupted one's too
            _save_session(store, _resources(gpu, time.monotonic() - started))
        if _STAGES not in store.document_names():  # a run resumed after it saved them keeps them
            outcomes = [dict(outcome) for outcome in parts.controller.curriculum.outcomes]
            store.save_document(_STAGES, {"stages": outcomes})
        return {**ending(parts.controller.curriculum, context), "resources": _sessions(store)}

    def parts(self, planned: Run, sub_seeds: Mapping[str, int], output: Path) -> Parts:
        """The run's components and controller. Everything is checked before anything is
        written: only then is the output's access log opened.

        Raises:
            ValueError: As `__call__`.
        """
        settings, levels = self.settings, planned.configuration
        register_components()
        spec = load_config(settings.specification)
        symbol, where = _operation(spec, levels["operation"])
        condition = f"{levels['view']} {levels['utterances']}"
        if condition not in spec["conditions"]:
            raise ValueError(
                f"the specification has no condition {condition!r}; it has "
                f"{', '.join(spec['conditions'])}"
            )
        protocols = load_config(settings.protocols)
        if levels["protocol"] not in protocols:
            raise ValueError(
                f"{settings.protocols} has no protocol {levels['protocol']!r}; it has "
                f"{', '.join(protocols)}"
            )
        configuration = " ".join(levels[name] for name in CONFIGURATION_KEY if name in levels)
        changes = _level_settings(settings, levels)
        rate = planned.learning_rate
        guards = list(load_config(settings.guards)["guards"])
        unknown = [guard for guard in guards if guard not in (*BEFORE, *AFTER)]
        if unknown:
            raise ValueError(
                f"the run can't build the guards {', '.join(unknown)}; it builds "
                f"{', '.join((*BEFORE, *AFTER))}"
            )
        seeds = settings.model.seeds
        missing = sorted(name for name in seeds.values() if name not in sub_seeds)
        if missing:
            raise ValueError(
                f"model.seeds names sub-seeds the design doesn't give: {', '.join(missing)}; it "
                f"gives {', '.join(sub_seeds) or 'none'}"
            )
        task = load_task(where)
        protocol = _constructed(protocols[levels["protocol"]], settings, levels)
        windowed = any(
            entry["stage"] == "learn_from_windows" for entry in protocol["training"].values()
        )
        unseeded = sorted(set(WINDOW_SEEDS.values()) - set(sub_seeds)) if windowed else []
        if unseeded:
            raise ValueError(
                f"batches {levels['batches']!r} trains on windows, which need the sub-seeds "
                f"{', '.join(unseeded)}, which the design doesn't give; it gives "
                f"{', '.join(sub_seeds) or 'none'}"
            )
        validation = load_config(settings.validation)
        protocol = {
            **protocol,
            "units": [
                {
                    **unit,
                    "monitor": [
                        *unit["monitor"],
                        *(r for r in settings.monitor_also if r not in unit["monitor"]),
                    ],
                }
                for unit in protocol["units"]
            ],
        }
        roles = sorted(
            {role for unit in protocol["units"] for role in unit["monitor"]}
            | {unit["confirm"].partition(".")[0] for unit in protocol["units"] if "confirm" in unit}
        )  # each unit's validation roles, and its confirmation's
        assessed = {role: validation[role] for role in roles}
        finals = {name: load_config(path)[name] for name, path in settings.finals.items()}
        doubled = settings.double_limit
        again = {} if doubled is None else _double_limit(doubled, finals)
        stores = (
            settings.parameters is not None and configuration in settings.parameters.configurations
        )
        wanted = sorted(
            {name for a in [*assessed.values(), *finals.values()] for name in a["collections"]}
        )

        # Checked: from here on the run writes to its output.
        RecordStore(output)  # a store first: it refuses a folder holding anything else
        root = Path(settings.collections)
        named = ("operation", "protocol", "utterances", "view")
        others = [level for factor, level in levels.items() if factor not in named]
        label = f"{' '.join([*(levels[name] for name in named), *others])} run {planned.run}"
        loaded = load(
            root,
            settings.part,
            task.name,
            task,
            condition,
            purpose="evaluation",
            log=AccessLog(output / "access.jsonl"),
            label=label,
            collections=wanted,
        )
        workspace = dict(loaded.workspace)
        training = _training(protocol["training"], where, workspace, spec, settings, sub_seeds)
        limit = {} if settings.limit is None else {"limit": settings.limit}
        store = {"store": True} if stores else {}  # the stored parameters
        curriculum = CurriculumController({**protocol, "training": training, **limit, **store})
        model_settings = {
            **settings.model.settings,
            **{key: workspace[key] for key in settings.model.condition if key in workspace},
            **{name: sub_seeds[source] for name, source in seeds.items()},
            **({"learning_rate": rate} if rate is not None else {}),
            **changes,
        }
        device = {} if self.device is None else {"device": self.device}
        placed = {**model_settings, **device}  # the model document keeps model_settings
        if settings.model.name not in registry.names() and _torch_installed():
            from ssap_arithmetic.models.torch import register_components as register_torch

            register_torch()  # PyTorch's models: named only once PyTorch is imported
        model = registry.create(settings.model.name, placed)
        bands = _bands(training_bands(spec, symbol, task), settings.operand_digits)
        membership = [root / part / "reserved.txt" for part in (settings.part, "holdout-1")]
        components: dict[str, Any] = {
            MODEL: model,
            "stream": TrainingStream(
                task,
                reserved=reserved(*[path for path in membership if path.exists()]),
                seed=sub_seeds["training_stream"],
            ),
            "bands": bands,
            "exposure": Exposure(item.id for item in bands["shortest"].items),
            "ledger": CostLedger(),
            "losses": LossLog(),
            **{
                role: assessments.create("workspace", given, collections=loaded, task=task)
                for role, given in assessed.items()
            },
            **{
                f"final-{name}": assessments.create(
                    "workspace", given, collections=loaded, task=task
                )
                for name, given in finals.items()
            },
            **{f"double-limit-{name}": Again(given, loaded, task) for name, given in again.items()},
        }
        if windowed:  # the windows a block leaves for the next
            components["carry"] = WindowCarry()
        if settings.collator is not None:
            entry = settings.collator
            given = {
                **entry.settings,
                **{key: workspace[key] for key in entry.condition if key in workspace},
            }
            components["collator"] = collators.create(entry.name, given)
        baseline = json.loads((root / "baseline" / "manifest.json").read_text(encoding="utf-8"))
        context = {
            "settings": settings,
            "task": task.name,
            "condition": condition,
            "model": {"name": settings.model.name, "settings": placed},  # the guards' models
            "stream_seed": sub_seeds["training_stream"],
            "log": output / "access.jsonl",
            "allowed": wanted,
            "holdout_purpose": baseline["holdout_purpose"],
        }
        controller = RunController(
            curriculum,
            before=_diagnose([g for g in guards if g in BEFORE], context),
            finals={"stage": "final_assessments", "settings": {"finals": list(finals)}},
            double_limit=None
            if settings.double_limit is None
            else {
                "stage": "double_limit_assessments",
                "settings": {
                    "finals": list(again),
                    "step_limit": dict(settings.double_limit.step_limit),
                },
            },
            after=_diagnose([g for g in guards if g in AFTER], context),
        )
        torch = "torch" in sys.modules  # the model brought PyTorch in: its state holds tensors
        if torch:
            from ssap_arithmetic.models.torch import register_components as register_torch

            register_torch()
        made = type(model)
        document = {"model": f"{made.__module__}:{made.__qualname__}", "settings": model_settings}
        return Parts(components, controller, document, "torch" if torch else "json")


def paper_run(
    settings: RunSettings | Mapping[str, Any],
    *,
    device: str | None = None,
    workers: int | None = None,
) -> PaperRun:
    """The paper's run function for `settings` (run.yaml's), on `device` with `workers`
    (module docstring, "The machine"): the launcher's `run`."""
    return PaperRun(settings, device=device, workers=workers)


# The run's controller


class RunController:
    """Decides a run: the guards before training, then the curriculum's decisions until it
    stops, then a checkpoint, then the final tests, then the double-limit ones, then the
    guards after; then it stops. An entry that is None is left out.

    Args:
        curriculum: The curriculum controller, which decides training.
        before: The `diagnose` entry before training, or None.
        finals: The `final_assessments` entry.
        after: The `diagnose` entry after the final tests, or None.
        double_limit: The `double_limit_assessments` entry, or None.
    """

    _FORMATION = "formation"

    def __init__(
        self,
        curriculum: CurriculumController,
        *,
        before: dict[str, Any] | None,
        finals: dict[str, Any],
        after: dict[str, Any] | None,
        double_limit: dict[str, Any] | None = None,
    ) -> None:
        self.curriculum = curriculum
        steps = (before, self._FORMATION, _CHECKPOINT, finals, double_limit, after)
        self.steps: list[dict[str, Any] | str] = [step for step in steps if step is not None]
        self.position = 0  # the step deciding next; len(steps) once the run is over

    def procedure(self) -> list[dict[str, Any]]:
        """Every entry it can decide: the run's procedure list."""
        entries: list[dict[str, Any]] = []
        for step in self.steps:
            entries += self.curriculum.procedure() if step == self._FORMATION else [step]  # type: ignore[list-item]
        return [entry for i, entry in enumerate(entries) if entry not in entries[:i]]

    def decide(self, context: RunContext, last_error: Exception | None) -> dict[str, Any] | None:
        """The next entry, or None once the guards after the finals have been decided.

        Raises:
            Exception: `last_error`: every entry was checked before the run.
        """
        if last_error is not None:
            raise last_error
        while self.position < len(self.steps):
            step = self.steps[self.position]
            if step == self._FORMATION:
                decision: dict[str, Any] | None = self.curriculum.decide(context, None)
                if decision is not None:
                    return decision
                self.position += 1  # training has ended
                continue
            self.position += 1
            assert isinstance(step, dict)
            return step
        return None

    def export_state(self) -> dict[str, Any]:
        """Where the run is, and the curriculum's state: plain data, for a checkpoint."""
        return {"position": self.position, "curriculum": self.curriculum.export_state()}

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Return to what `export_state` saved."""
        self.position = int(state["position"])
        self.curriculum.restore_state(state["curriculum"])


# The final assessments


@dataclass(frozen=True)
class FinalAssessmentsSettings:
    """Settings for the final_assessments stage."""

    finals: list[str] = setting(
        min_length=1, description="The final tests, each the component final-<name>."
    )
    ledger: str = setting("ledger", min_length=1, description="The cost ledger's role.")


class FinalAssessments:
    """Tests the selected agent with each final test, saving its results as
    `results/final-<name>`, then saves the cost ledger's `costs`: the documents the per-run
    records read. Their names are fixed, never a resumed session's: a document a stopped run
    already wrote is kept, not written again."""

    Settings = FinalAssessmentsSettings

    def __init__(self, config: FinalAssessmentsSettings) -> None:
        self.config = config
        finals = tuple(f"final-{name}" for name in config.finals)
        self.requires = (MODEL, "store", config.ledger, *finals)
        self.publishes = ()

    async def run(self, context: RunContext) -> None:
        parts = context.components
        store = parts["store"]
        written = set(store.document_names())
        for name in self.config.finals:
            run_id = f"final-{name}"
            if f"results/{run_id}" in written:
                continue
            results = await parts[run_id].run(
                parts[MODEL],
                run_id=run_id,
                seed=context.seed(run_id),
                model_info=dict(context.counters),
            )
            save_results(store, results)
        if "costs" not in written:
            store.save_document("costs", parts[self.config.ledger].costs())


# The longer step limit


class Again:
    """A final test made again over some of its problems: its settings, with
    the longer step limit in place of its own, and the run's collections and task.

    Args:
        settings: The final's assessment settings.
        collections: The run's loaded collections.
        task: The run's task.
    """

    def __init__(self, settings: Mapping[str, Any], collections: Loaded, task: Any) -> None:
        self.settings, self.collections, self.task = dict(settings), collections, task

    def over(self, ids: Collection[str], step_limit: Mapping[str, int | float]) -> Any:
        """The assessment of the problems `ids`, in the collections' order, under `step_limit`."""
        chosen = self.collections.only(lambda drawn: drawn.instance.id in ids)
        given = {**self.settings, "step_limit": dict(step_limit)}
        return assessments.create("workspace", given, collections=chosen, task=self.task)


@dataclass(frozen=True)
class DoubleLimitAssessmentsSettings:
    """Settings for the double_limit_assessments stage."""

    finals: list[str] = setting(
        min_length=1,
        description="The finals run again, each with the component double-limit-<name>.",
    )
    step_limit: dict[str, int | float] = setting(
        description="The step limit they are run again under, such as {times_teacher_steps: 3}."
    )


class DoubleLimitAssessments:
    """Assesses again, under the longer step limit, the problems of each final whose attempt
    reached its step limit (its `truncated` is 1), saving `results/double-limit-<name>` (none for
    a final with no such problem), then the document `double-limit`: the step limit, and how many
    problems of each
    final were run again. A document a stopped run already wrote is kept, not written again, and
    a run that wrote `double-limit` has nothing left to do."""

    Settings = DoubleLimitAssessmentsSettings

    def __init__(self, config: DoubleLimitAssessmentsSettings) -> None:
        self.config = config
        self.requires = (MODEL, "store", *(f"double-limit-{name}" for name in config.finals))
        self.publishes = ()

    async def run(self, context: RunContext) -> None:
        parts = context.components
        store = parts["store"]
        written = set(store.document_names())
        if "double-limit" in written:
            return
        rerun = {}
        for name in self.config.finals:
            final = store.load_document(f"results/final-{name}")
            out = {
                instance["instance_id"]
                for instance in final["instances"]
                if instance["values"]["truncated"]["value"] == 1
            }
            rerun[name] = len(out)
            run_id = f"double-limit-{name}"
            if not out or f"results/{run_id}" in written:
                continue
            assessment = parts[run_id].over(out, self.config.step_limit)
            results = await assessment.run(
                parts[MODEL],
                run_id=run_id,
                seed=context.seed(run_id),
                model_info=dict(context.counters),
            )
            save_results(store, results)
        store.save_document(
            "double-limit", {"step_limit": dict(self.config.step_limit), "rerun": rerun}
        )


def register_components() -> None:
    """Register what a paper run uses: this repository's stages, and the final_assessments and
    double_limit_assessments stages (PyTorch's components, the agent's among them, are registered
    where the model needs them). Safe to call more than once."""
    from ssap_arithmetic.train import register_components as register_stages

    register_stages()
    stage_registry.register("final_assessments", FinalAssessments)
    stage_registry.register("double_limit_assessments", DoubleLimitAssessments)


# Building


def _operation(spec: Mapping[str, Any], operation: str) -> tuple[str, str]:
    """The specification's symbol and MODULE:NAME for the task named `operation`.

    Raises:
        ValueError: The specification has no such task.
    """
    names = {}
    for symbol, where in spec["operations"].items():
        name = load_task(where).name
        names[name] = (symbol, where)
    if operation not in names:
        raise ValueError(
            f"the specification has no operation {operation!r}; it has {', '.join(names)}"
        )
    return names[operation]


def _double_limit(double_limit: DoubleLimit, finals: Mapping[str, Any]) -> dict[str, Any]:
    """The finals `double_limit` runs again, each with its assessment's settings.

    Raises:
        ValueError: A final it names that isn't one of the run's, or doesn't measure
            `truncated`, by which the problems that reached the step limit are found.
    """
    for name in double_limit.finals:
        if name not in finals:
            raise ValueError(
                f"double_limit names the final {name!r}, which isn't one of the run's finals "
                f"({', '.join(finals)})"
            )
        if "truncated" not in finals[name]["measurements"]:
            raise ValueError(
                f"double_limit names the final {name!r}, which doesn't measure truncated: the "
                "problems that reached the step limit can't be found"
            )
    return {name: finals[name] for name in double_limit.finals}


def _level_settings(settings: RunSettings, levels: Mapping[str, str]) -> dict[str, Any]:
    """The model settings the configuration's other factors give: for each factor `levels`
    maps, its level's settings.

    Raises:
        ValueError: A factor that is neither read by name nor mapped; a level its factor
            doesn't map; a `batches` level the settings don't hold. Each is named.
    """
    changes: dict[str, Any] = {}
    for factor, level in levels.items():
        if factor == "batches" and level not in settings.batches:
            raise ValueError(
                f"batches has no entry {level!r}; it has {', '.join(settings.batches) or 'none'}"
            )
        if factor in FACTORS:
            continue
        if factor not in settings.levels:
            raise ValueError(
                f"the configuration's factor {factor!r} is neither one the run reads "
                f"({', '.join(FACTORS)}) nor in levels ({', '.join(settings.levels) or 'none'})"
            )
        mapped = settings.levels[factor]
        if level not in mapped:
            raise ValueError(
                f"levels doesn't map {factor} = {level!r}; it maps "
                f"{', '.join(mapped) or 'no level'} of {factor}"
            )
        changes |= mapped[level]
    return changes


def _constructed(
    protocol: Mapping[str, Any], settings: RunSettings, levels: Mapping[str, str]
) -> dict[str, Any]:
    """The protocol with the configuration's batch construction: `batches`' entry
    for the level in place of each of its learn_from_teacher trainings, its settings over the
    training's own. Without a `batches` factor, the protocol as it is."""
    if "batches" not in levels:
        return dict(protocol)
    entry = settings.batches[levels["batches"]]
    training = {
        name: {
            **given,
            "stage": entry["stage"],
            "settings": {**given.get("settings", {}), **entry.get("settings", {})},
        }
        if given["stage"] == "learn_from_teacher"
        else given
        for name, given in protocol["training"].items()
    }
    return {**protocol, "training": training}


def _training(
    training: Mapping[str, Any],
    where: str,
    workspace: Mapping[str, Any],
    spec: Mapping[str, Any],
    settings: RunSettings,
    sub_seeds: Mapping[str, int],
) -> dict[str, dict[str, Any]]:
    """The protocol's trainings, each stage given the run's values: the task, the condition's
    workspace as the teacher pass recorded it with the specification's `pass_budget` as its step
    limit, the specification's teacher and the collator; learn_from_teacher the batch size and
    workers; learn_from_windows the workers and its two sub-seeds. The protocol's own values are
    kept."""
    common = {
        "task": where,
        "condition": {**workspace, "step_limit": dict(spec["pass_budget"])},
        "teacher": dict(spec["teacher"]),
        **({"collator": "collator"} if settings.collator is not None else {}),
    }
    filled: dict[str, dict[str, Any]] = {}
    for name, entry in training.items():
        given = {**entry.get("settings", {}), **common}
        if entry["stage"] == "learn_from_teacher":
            given |= {"batch_size": settings.batch_size, "workers": settings.workers}
        elif entry["stage"] == "learn_from_windows":
            seeds = {name: sub_seeds[source] for name, source in WINDOW_SEEDS.items()}
            given |= {"workers": settings.workers, **seeds}
        filled[name] = {**entry, "settings": given}
    return filled


def _bands(bands: dict[str, Band], digits: tuple[int, int] | None) -> dict[str, Band]:
    """The bands, their cells cut to operands of `digits` (the fewest and most); a band of cells
    left with none is dropped. Bands of items (the shortest problems) are kept as they are."""
    if digits is None:
        return bands
    low, high = digits
    cut = {}
    for name, band in bands.items():
        if band.items:
            cut[name] = band
            continue
        cells = tuple(c for c in band.cells if all(low <= n <= high for n in c["lengths"]))
        if cells:
            cut[name] = Band(name, cells=cells)
    return cut


def _diagnose(guards: list[str], run: Mapping[str, Any]) -> dict[str, Any] | None:
    """The `diagnose` entry running `guards`, each built from the run, or None for none."""
    if not guards:
        return None
    settings: RunSettings = run["settings"]
    subjects = {
        "protected-sources": (
            "protected-sources",
            {
                "specification": settings.specification,
                "bands": BANDS,
                "root": settings.collections,
                "part": settings.part,
                "task": run["task"],
                "seed": run["stream_seed"],
                "draws": settings.draws,
                "mix": [{"band": "all", "weight": 1.0}],
            },
        ),
        "collection-access": (
            "collection-access",
            {
                "log": str(run["log"]),
                "allowed": list(run["allowed"]),
                "holdout_purpose": run["holdout_purpose"],
            },
        ),
    }
    assessment = {
        "model": run["model"],
        "root": settings.collections,
        "task": run["task"],
        "condition": run["condition"],
        "collection": GUARD_COLLECTION,
        "assessment": str(GUARD_ASSESSMENT),
        "times_teacher_steps": ASSESSMENT_STEP_LIMIT,
    }
    for check in ("no-learning-in-assessment", "order-independence"):
        subjects[check] = ("assessment", assessment)
    checks = [
        {"subject": subjects[guard][0], "settings": subjects[guard][1], "check": guard}
        for guard in guards
    ]
    return {"stage": "diagnose", "settings": {"checks": checks, "guards": list(guards)}}


def _torch_installed() -> bool:
    return importlib.util.find_spec("torch") is not None


def _gpu(model: Any) -> Any:
    """The GPU the model is on, its peak-memory statistics reset for the session; None for a
    model on the CPU or with no device."""
    device = getattr(model, "device", None)
    if getattr(device, "type", None) != "cuda":
        return None
    import torch

    torch.cuda.reset_peak_memory_stats(device)
    return device


def _save_session(store: RecordStore, resources: Mapping[str, Any]) -> None:
    """Save a session's resources as the next `resources/<k>`."""
    held = [name for name in store.document_names() if name.startswith("resources/")]
    store.save_document(f"resources/{len(held)}", dict(resources))


def _sessions(store: RecordStore) -> dict[str, Any]:
    """The run's resources over every session: each session's device in order,
    joined by ", "; the wall-clock seconds summed; the largest peak memory (None on the CPU)."""
    count = sum(name.startswith("resources/") for name in store.document_names())
    sessions = [store.load_document(f"resources/{k}") for k in range(count)]
    peaks = [s["peak_memory_bytes"] for s in sessions if s["peak_memory_bytes"] is not None]
    return {
        "device": ", ".join(s["device"] for s in sessions),
        "wall_clock_seconds": sum(s["wall_clock_seconds"] for s in sessions),
        "peak_memory_bytes": max(peaks) if peaks else None,
    }


def _resources(gpu: Any, seconds: float) -> dict[str, Any]:
    """The session's resources: the GPU's name (or cpu), its wall-clock seconds, and the peak
    memory allocated on the GPU in bytes (None on the CPU)."""
    if gpu is None:
        return {"device": "cpu", "wall_clock_seconds": seconds, "peak_memory_bytes": None}
    import torch

    return {
        "device": torch.cuda.get_device_name(gpu),
        "wall_clock_seconds": seconds,
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated(gpu)),
    }
