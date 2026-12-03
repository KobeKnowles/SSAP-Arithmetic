"""The main configuration's baseline agents tested on the redesign's longer-length test set.

The paper's redesign: "The main configuration's baseline agents are tested on the new problems at
L=6 to 8 only, because their training did not exclude the new in-range problems ... Both
configurations of a pair are therefore tested on the same longer-length problems." So each
trained agent of the main configuration (rules.yaml's `main`) on an operation the redesign has
(addition and subtraction) is tested on the redesign's `longer-length` set, every problem of
which is at L = 6 to 8:

    assess_main("configs/baseline/launch.yaml")   # the ids of the runs it tested

Each entry the per-run records count (`completed` or `phase_budget`, not invalidated) whose
output is here and whose store has no `results/final-longer-length-redesign` is tested as the
holdout test tests (study/holdout.py): its model rebuilt from the run's `model` document and
restored from its last checkpoint (the end of training, the selected agent); the redesign's
longer-length set loaded under the run's condition for evaluation, so the step limit is 1.5
times the teacher's steps from the redesign's teacher pass, and logged in the run's access log;
the run's longer-length test (assessment.yaml's, the paper's) run on it; the results saved as
`results/final-longer-length-redesign`, which `collect` keeps as a later result and the per-run
records read. A run tested already is skipped, so running it again is safe.
"""

import asyncio
import json
from pathlib import Path
from typing import Any

from ssapling.core import load_config, load_named, validate_settings
from ssapling.evaluate import assessments, save_results
from ssapling.train import derive_seed

from ssap_arithmetic.data.access import AccessLog
from ssap_arithmetic.data.collections import load
from ssap_arithmetic.evidence.launchfile import load_launch_file
from ssap_arithmetic.evidence.ledger import entries
from ssap_arithmetic.evidence.rules import load_rules
from ssap_arithmetic.models.checkpoints import MODEL, checkpoints, is_run, model_state, opened
from ssap_arithmetic.study.run import RunSettings, _operation, register_components
from ssap_arithmetic.tasks import load_task

__all__ = ["PART", "RESULT", "assess_main", "assessed"]

PART = "redesign"  # the redesign's test problems
FINAL = "longer-length"  # the final whose settings and collection name it takes
RESULT = "final-longer-length-redesign"
RULES = Path("configs/baseline/rules.yaml")
_DONE = ("completed", "phase_budget")  # done; the per-run records count these if valid


def assess_main(launch_file: str | Path) -> list[str]:
    """Test each trained main-configuration agent here on the redesign's longer-length set
    (module docstring); the ids tested, in start order.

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
    main = load_rules(RULES).main
    root = Path(settings.collections)
    manifest = json.loads((root / PART / "manifest.json").read_text(encoding="utf-8"))
    settings_of = load_config(Path(settings.finals[FINAL]))[FINAL]
    done = []
    for entry in entries(Path(launch.ledger)):
        levels, output = entry["configuration"], Path(launch.outputs) / entry["id"]
        if (
            entry["status"] not in _DONE
            or entry["invalidation"] is not None
            or any(levels.get(factor) != level for factor, level in main.items())
            or levels["operation"] not in manifest["tasks"]
            or not is_run(output)
            or f"results/{RESULT}" in opened(output).document_names()
        ):
            continue
        agent = checkpoints(output)[0]
        found = assessed(entry, output, root, spec, settings_of, agent, part=PART, result=RESULT)
        save_results(opened(output), found)
        done.append(entry["id"])
    return done


def assessed(
    entry: dict[str, Any],
    output: Path,
    root: Path,
    spec: Any,
    given: Any,
    checkpoint: str,
    *,
    part: str,
    result: str,
) -> Any:
    """The agent of the run at `output` tested on `part`'s longer-length set: its model rebuilt
    from the run's `model` document and restored from `checkpoint` (a checkpoint or best
    snapshot); the collection loaded under the entry's condition for evaluation and logged in the
    run's access log; its results named `result`, its seed derived from the entry's seed and
    `result`. `assess_main` passes the run's latest checkpoint and the redesign's part and result;
    the control's retest (study/control/retest.py) passes its own.

    Raises:
        ValueError: The run holds no checkpoint or snapshot `checkpoint`.
    """
    levels = entry["configuration"]
    _, where = _operation(spec, levels["operation"])
    task = load_task(where)
    document = opened(output).load_document(MODEL)
    model = load_named(document["model"], "model")(document["settings"])
    model.restore_state(model_state(output, checkpoint))
    label = (
        f"{levels['operation']} {levels['protocol']} {levels['utterances']} {levels['view']} "
        f"run {entry['run']}: {part}'s {FINAL}"
    )
    loaded = load(
        root,
        part,
        task.name,
        task,
        f"{levels['view']} {levels['utterances']}",
        purpose="evaluation",
        log=AccessLog(output / "access.jsonl"),
        label=label,
        collections=given["collections"],
    )
    assessment = assessments.create("workspace", given, collections=loaded, task=task)
    seed = derive_seed(entry["seed"], f"assessment-{result}")
    return asyncio.run(assessment.run(model, run_id=result, seed=seed))
