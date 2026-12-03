"""Testing the stored checkpoints, for the paper's checks on reporting choices.

Each run of the main configuration stores its parameters at every validation; testing them after
training lets the selection on the test set and the stricter stopping rules be replayed. Each
stored set is tested on the uniform samples of the in-range and longer-length test sets, in full,
at the usual step limit, beside that validation's costs: no targeted problems, no subsampling.

    test_stored_checkpoints("configs/baseline/launch.yaml")   # the ids of the runs it tested

It takes each entry of the launch file's ledger that is done (completed, or phase_budget: trained
to the training cap) and whose output, here, holds stored parameters (`parameters/<stage>`
documents, which `store_parameters` writes: train/stored.py). For each stored set (one per stage;
a stage stored again by a resumed session, the latest session's) not yet tested:

1. the model is rebuilt from the run's `model` document, once per run, and given the set's
   parameters (`restore_parameters`: no optimiser state is stored, and none is needed);
2. each of the run settings' `parameters.finals` is tested with that final's own assessment
   settings, so at its own step limit, over the problems `parameters.where` keeps (the paper's:
   the uniform sample), under the run's condition, and saved as `results/stored-<stage>-<final>`;
3. the set's summary is saved as `stored/<stage>`: its unit, episodes, aggregate, value and
   costs as the run stored them, and each final's aggregates. `collect` keeps these in the
   run's record (the `test-stored-checkpoints` command collects afterwards); the parameters stay
   in the run's output.

The baseline's sets (the part `baseline`) are opened for evaluation, logged in the run's access
log as "stored parameters". A set whose summary exists is skipped, and a result saved before a
stop isn't made again, so the command can be run again after a stop.
"""

import asyncio
import re
from pathlib import Path
from typing import Any

from ssapling.core import load_config, load_named, validate_settings
from ssapling.data import RecordStore
from ssapling.evaluate import assessments, save_results
from ssapling.train import derive_seed

from ssap_arithmetic.data.access import AccessLog
from ssap_arithmetic.data.collections import load
from ssap_arithmetic.evidence.launchfile import load_launch_file
from ssap_arithmetic.evidence.ledger import entries
from ssap_arithmetic.models.checkpoints import MODEL, is_run, opened
from ssap_arithmetic.study.run import RunSettings, StoredParameters, _operation, register_components
from ssap_arithmetic.tasks import load_task

__all__ = ["stored_sets", "test_stored_checkpoints"]

_DONE = ("completed", "phase_budget")  # the endings whose stored sets are tested
_STORED = re.compile(r"^(?:resume-(?P<session>\d+)/)?parameters/(?P<stage>\d+)$")


def stored_sets(names: Any) -> dict[int, str]:
    """Each stored set among the document names `names`, by its stage: its document's name, the
    latest session's when two sessions stored one stage."""
    found: dict[int, tuple[int, str]] = {}
    for name in names:
        match = _STORED.match(name)
        if match is None:
            continue
        stage, session = int(match["stage"]), int(match["session"] or 0)
        if stage not in found or session > found[stage][0]:
            found[stage] = (session, name)
    return {stage: name for stage, (_, name) in sorted(found.items())}


def test_stored_checkpoints(launch_file: str | Path) -> list[str]:
    """Test each stored parameter set here (module docstring); the ids of the runs it tested
    something of.

    Raises:
        ValueError: The run settings have no `parameters`, or name a final they don't hold.
        ConfigError: The launch file or its run settings are malformed.
    """
    launch = load_launch_file(launch_file)
    given = launch.settings
    settings = validate_settings(
        RunSettings, load_config(Path(given)) if isinstance(given, str) else given
    )
    wanted = settings.parameters
    if wanted is None:
        raise ValueError(
            "the run settings have no `parameters`: nothing says which finals a stored set is "
            "tested on"
        )
    unknown = [name for name in wanted.finals if name not in settings.finals]
    if unknown:
        raise ValueError(
            f"parameters names the finals {', '.join(unknown)}, which the run settings don't "
            f"hold ({', '.join(settings.finals)})"
        )
    register_components()
    spec = load_config(Path(settings.specification))
    finals = {name: load_config(settings.finals[name])[name] for name in wanted.finals}
    assessed = []
    for entry in entries(Path(launch.ledger)):
        output = Path(launch.outputs) / entry["id"]
        if entry["status"] not in _DONE or not is_run(output):
            continue
        store = opened(output)
        names = set(store.document_names())
        sets = list(stored_sets(names).items())
        due = {stage: name for stage, name in sets if f"stored/{stage}" not in names}
        if due:
            _assess(entry, output, store, due, settings, wanted, finals, spec)
            assessed.append(entry["id"])
    return assessed


def _assess(
    entry: dict[str, Any],
    output: Path,
    store: RecordStore,
    due: dict[int, str],
    settings: RunSettings,
    wanted: StoredParameters,
    finals: dict[str, Any],
    spec: Any,
) -> None:
    """Test the run's stored sets `due` (stage: document) on each final, saving each result and
    each set's summary."""
    levels = entry["configuration"]
    _, where = _operation(spec, levels["operation"])
    task = load_task(where)
    document = store.load_document(MODEL)
    model = load_named(document["model"], "model")(document["settings"])
    label = (
        f"{levels['operation']} {levels['protocol']} {levels['utterances']} {levels['view']} "
        f"run {entry['run']}: stored parameters"
    )
    loaded = load(
        Path(settings.collections),
        "baseline",
        task.name,
        task,
        f"{levels['view']} {levels['utterances']}",
        purpose="evaluation",
        log=AccessLog(output / "access.jsonl"),
        label=label,
        collections=sorted({name for given in finals.values() for name in given["collections"]}),
    )
    chosen = loaded.only(
        lambda drawn: all(
            drawn.instance.descriptors.get(name) == value for name, value in wanted.where.items()
        )
    )
    made = {
        name: assessments.create("workspace", given, collections=chosen, task=task)
        for name, given in finals.items()
    }
    for stage, name in due.items():
        held = store.load_document(name)
        model.restore_parameters(held["parameters"])
        results = {}
        for final, assessment in made.items():
            run_id = f"stored-{stage}-{final}"
            if f"results/{run_id}" not in store.document_names():
                seed = derive_seed(entry["seed"], f"assessment-{run_id}")
                save_results(store, asyncio.run(assessment.run(model, run_id=run_id, seed=seed)))
            results[final] = store.load_document(f"results/{run_id}")["aggregates"]
        summary = {key: held[key] for key in ("unit", "episodes", "aggregate", "value", "costs")}
        store.save_document(f"stored/{stage}", {**summary, "results": results})
