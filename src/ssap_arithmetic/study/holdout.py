"""The holdout test: each trained agent tested on its operation's first holdout.

`test_holdout(launch_file)` tests each trained agent of the launch file's ledger on its
operation's holdout set (`configs/shared/holdout.yaml`):

    test_holdout("configs/baseline/launch.yaml")   # the ids of the runs it tested

Each entry the per-run records count (`completed` or `phase_budget`, not invalidated: a run that
ended on its training cap is a trained agent too), whose output is here and whose store has no
`results/holdout-1`, is tested: its model is rebuilt from the run's `model` document and restored
from its last checkpoint (taken at training's end); the holdout set is loaded for
`holdout-assessment` under the run's condition and logged in the run's access log; the results
are saved as `results/holdout-1`, which `collect` keeps (the `test-holdout` command collects
afterwards). A run tested already is skipped.

`_assessed` takes the part, the checkpoint and the result's name, and gives the model beside the
results, so the second holdout's test (`study/control/second_holdout.py`) uses it too;
`test_holdout` passes the first holdout's part, the latest checkpoint and `holdout-1`.
"""

import asyncio
from pathlib import Path
from typing import Any

from ssapling.core import load_config, load_named, validate_settings
from ssapling.evaluate import assessments, save_results
from ssapling.train import derive_seed

from ssap_arithmetic.data.access import AccessLog
from ssap_arithmetic.data.collections import load
from ssap_arithmetic.evidence.launchfile import load_launch_file
from ssap_arithmetic.evidence.ledger import entries
from ssap_arithmetic.models.checkpoints import MODEL, checkpoints, is_run, model_state, opened
from ssap_arithmetic.study.run import RunSettings, _operation, register_components
from ssap_arithmetic.tasks import load_task

__all__ = ["HOLDOUT", "RESULT", "test_holdout"]

HOLDOUT = Path("configs/shared/holdout.yaml")
RESULT = "holdout-1"
_DONE = ("completed", "phase_budget")  # the launcher's done; the records count these uninvalidated


def test_holdout(launch_file: str | Path) -> list[str]:
    """Test each trained agent here on its holdout set (module docstring); the ids tested.

    Raises:
        ConfigError: The launch file or its run settings are malformed.
    """
    launch = load_launch_file(launch_file)
    given = launch.settings
    settings = validate_settings(
        RunSettings, load_config(Path(given)) if isinstance(given, str) else given
    )
    register_components()
    spec = load_config(Path(settings.specification))
    outer = load_config(HOLDOUT)["holdout"]
    formed = [
        (entry, Path(launch.outputs) / entry["id"])
        for entry in entries(Path(launch.ledger))
        if entry["status"] in _DONE
        and entry["invalidation"] is None
        and is_run(Path(launch.outputs) / entry["id"])
    ]
    assessed = []
    for entry, output in formed:
        store = opened(output)
        if f"results/{RESULT}" in store.document_names():
            continue
        found = _assessed(entry, output, settings, spec, outer, part="holdout-1",
                          checkpoint=checkpoints(output)[0], result=RESULT)[0]  # fmt: skip
        save_results(store, found)  # the model dropped at once: two never share a GPU
        assessed.append(entry["id"])
    return assessed


def _assessed(
    entry: dict[str, Any],
    output: Path,
    settings: RunSettings,
    spec: Any,
    outer: Any,
    *,
    part: str,
    checkpoint: str,
    result: str,
) -> tuple[Any, Any]:
    """The entry's agent, restored from `checkpoint`, tested on its operation's holdout in the
    holdout part `part`, the results named `result`: (results, the model)."""
    levels = entry["configuration"]
    _, where = _operation(spec, levels["operation"])
    task = load_task(where)
    document = opened(output).load_document(MODEL)
    model = load_named(document["model"], "model")(document["settings"])
    model.restore_state(model_state(output, checkpoint))
    which = "holdout test" if part == "holdout-1" else f"holdout test of {part}"
    label = (
        f"{levels['operation']} {levels['protocol']} {levels['utterances']} {levels['view']} "
        f"run {entry['run']}: {which}"
    )
    loaded = load(
        Path(settings.collections),
        part,
        task.name,
        task,
        f"{levels['view']} {levels['utterances']}",
        purpose="holdout-assessment",
        log=AccessLog(output / "access.jsonl"),
        label=label,
    )
    assessment = assessments.create("workspace", outer, collections=loaded, task=task)
    seed = derive_seed(entry["seed"], f"assessment-{result}")
    return asyncio.run(assessment.run(model, run_id=result, seed=seed)), model
