"""The reused and continued agents on the control's test problems.

The redesign's 5x5 view agents (at 1e-4), the baseline's main-configuration agents and main
trained longer are tested on the control's longer-length set only. The control's own agents were
tested on its test problems when their training ended; these weren't.

    assess("configs/baseline/launch.yaml")    # the baseline's main agents here
    assess("configs/redesign/launch.yaml")    # the redesign's 5x5 agents here
    assess_continuation(entry, output, collected, settings=..., problems=...)   # trained longer

- **`assess`:** each entry of the launch file's ledger that is done (`completed` or
  `phase_budget`), not invalidated, of the main configuration or the 5x5 view (the rules'
  levels), on an operation the control's draw holds, whose output is here and has no result on
  the control's draw, is tested as the redesign's `test-main-agents` tests (its `assessed`, its
  second caller): its model restored from the selected checkpoint its ledger entry records
  (`checkpoint`: `best/best-all/<N>`, under `resume-<k>/` for a run that ended in a later
  session), the control's longer-length set loaded under the run's condition for evaluation
  (every sample: the uniform sample, and each structural family's), the step limit 1.5 times the
  teacher's steps from the control's teacher pass, the result saved as
  `results/final-longer-length-control`. The control's own launch file is refused: its agents
  were tested on this draw when trained.
- **`assess_continuation`:** a main trained longer store that has ended (its `continuation`
  document) and its source's baseline ledger entry. The store's final state, its latest
  checkpoint (the continuation's end; the source's ledger checkpoint is the source's agent), is
  tested as above, under the entry's configuration and seed, and saved in the store; then its
  record is written in `<collected>/<source id>`: `continuation`; `costs`, the cost ledger's
  costs at that checkpoint (its total keeps the training steps after the source's selected
  checkpoint, as the paper's cost does); the result without its instances; and its per-problem
  table under `problems`, as `collect` keeps a run's. The record is written whole beside its
  place and then renamed into it, as `collect` writes a run, so one cut short is never left in
  place. Run again, it tests nothing, and writes the record only if it isn't there.
"""

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ssapling.core import load_config, validate_settings
from ssapling.data import RecordStore
from ssapling.evaluate import save_results

from ssap_arithmetic.evidence.collect import problems_table
from ssap_arithmetic.evidence.launchfile import Problems, load_launch_file
from ssap_arithmetic.evidence.ledger import entries
from ssap_arithmetic.evidence.rules import load_rules
from ssap_arithmetic.models.checkpoints import checkpoints, is_run, opened
from ssap_arithmetic.study.control.train_longer import CONTINUATION
from ssap_arithmetic.study.redesign.main_agents import FINAL, RULES, assessed
from ssap_arithmetic.study.run import RunSettings, register_components
from ssap_arithmetic.train.ledgers import CostLedger

__all__ = ["PART", "RESULT", "REUSED", "assess", "assess_continuation"]

PART = "control"  # the control's test problems
RESULT = "final-longer-length-control"
TABLE = "longer-length-control"  # the per-problem table's name: problems/final-<TABLE>
REUSED = ("main", "5x5 view")  # the rules' names of the configurations tested again
_DONE = ("completed", "phase_budget")  # the launcher's done; the records count these uninvalidated


def assess(launch_file: str | Path) -> list[str]:
    """Test each reused agent here on the control's test problems (module docstring); the ids
    tested, in start order.

    Raises:
        ConfigError: The launch file or its run settings are malformed.
        ValueError: The launch file's runs are the control's own; or a run's output lacks the
            checkpoint its ledger entry records, naming it.
    """
    launch = load_launch_file(launch_file)
    given = launch.settings
    settings = validate_settings(
        RunSettings, load_config(Path(given)) if isinstance(given, str) else given
    )
    if settings.part == PART:
        raise ValueError(
            f"{launch_file}'s runs are on part {PART}: they were tested on the control's test "
            "problems when trained, so `assess` takes the baseline's and the redesign's launch "
            "files only"
        )
    register_components()
    rules = load_rules(RULES)
    wanted = [rules.levels(name) for name in REUSED]
    spec = load_config(Path(settings.specification))
    root = Path(settings.collections)
    manifest = json.loads((root / PART / "manifest.json").read_text(encoding="utf-8"))
    settings_of = load_config(Path(settings.finals[FINAL]))[FINAL]
    done = []
    for entry in entries(Path(launch.ledger)):
        levels, output = entry["configuration"], Path(launch.outputs) / entry["id"]
        if (
            entry["status"] not in _DONE
            or entry["invalidation"] is not None
            or not any(_has(levels, want) for want in wanted)
            or levels["operation"] not in manifest["tasks"]
            or not is_run(output)
            or f"results/{RESULT}" in opened(output).document_names()
        ):
            continue
        found = assessed(
            entry, output, root, spec, settings_of, entry["checkpoint"], part=PART, result=RESULT
        )
        save_results(opened(output), found)
        done.append(entry["id"])
    return done


def assess_continuation(
    entry: Mapping[str, Any],
    output: str | Path,
    collected: str | Path,
    *,
    settings: Mapping[str, Any],
    problems: Problems,
) -> bool:
    """Test one main trained longer store on the control's test problems and write its record
    (module docstring); whether it tested (False when the store held its result already).

    Raises:
        ValueError: The store has no `continuation` document (it hasn't ended), or continues
            another run than `entry`'s, naming both; nothing is written.
    """
    output = Path(output)
    store = opened(output)
    names = store.document_names()
    if CONTINUATION not in names:
        raise ValueError(
            f"{output} has no `{CONTINUATION}` document: its continuation hasn't ended, so its "
            "last checkpoint isn't main trained longer's agent"
        )
    document = store.load_document(CONTINUATION)
    if document["source"] != entry["id"]:
        raise ValueError(
            f"{output} continues {document['source']}, not the entry given, {entry['id']}"
        )
    last = checkpoints(output)[0]  # the continuation's end
    assessing = f"results/{RESULT}" not in names
    if assessing:
        run_settings = validate_settings(RunSettings, settings)
        register_components()
        found = assessed(
            dict(entry),
            output,
            Path(run_settings.collections),
            load_config(Path(run_settings.specification)),
            load_config(Path(run_settings.finals[FINAL]))[FINAL],
            last,
            part=PART,
            result=RESULT,
        )
        save_results(store, found)
    final = store.load_document(f"results/{RESULT}")
    ledger = CostLedger()
    ledger.restore_state(store.load_document(last)["components"]["ledger"])
    record = {
        CONTINUATION: document,
        "costs": ledger.costs(),
        f"results/{RESULT}": {key: value for key, value in final.items() if key != "instances"},
        f"problems/{RESULT}": problems_table(final, TABLE, problems),
    }
    place = Path(collected) / entry["id"]
    if not place.exists():
        beside = place.with_name(f"{place.name}.tmp")
        shutil.rmtree(beside, ignore_errors=True)  # one cut short before
        kept = RecordStore(beside)
        for name, contents in record.items():
            kept.save_document(name, contents)
        beside.rename(place)
    return assessing


def _has(levels: Mapping[str, str], wanted: Mapping[str, str]) -> bool:
    """Whether a run's configuration has every one of `wanted`'s levels."""
    return all(levels.get(factor) == level for factor, level in wanted.items())
