"""Collecting runs: the documents the per-run records' numbers come from.

A run's output is mostly checkpoints and per-problem results, too large to keep in git. A
collected run is what the analysis reads of it, as a SSAPling record store, so the per-run
records' builder reads it as it reads the run's output:

- `costs`, as the run left it, and `stages`, each unit's outcome;
- each `results/final-*`, and each `results/holdout-*` (the holdout tests'), without its
  per-problem `instances` (run id, aggregates and provenance as they were): the per-run
  records' fields read aggregates only;
- `problems/final-<name>`, for each final the launch file's `problems` names: the final's
  per-problem table, by column, in the test's order: each problem's id, the declared
  descriptors (None for a problem without one, as a uniform-sample problem has no `family`) and
  the declared measurements' values (None where undefined, as efficiency on an incorrect
  problem):
  `{"final": name, "ids": [...], "descriptors": {name: [...]}, "measurements": {name: [...]}}`.
  A declared column that none of the final's problems has is refused. With no `problems`, no
  table is kept. For each holdout result `problems.holdouts` names that the run has
  (`results/<name>`, such as `results/holdout-1`, there only once the holdout test has run), the
  same table is kept as `problems/<name>`, its `final` "<name>"; a run without the result has
  no such table and isn't refused;
- the reporting-choice records: `double-limit`, as the run left it (the longer step limit, and
  how many problems of each final were run again under it); each `results/double-limit-<name>`
  without its instances and, for each name `problems.double_limit` lists, its per-problem table
  `problems/double-limit-<name>` (its `final` "double-limit-<name>"; a run none of whose
  problems reached the step limit has none; the table holds some of the final's problems only,
  so a declared descriptor none of them has, as when none is from the targeted sample, is None
  for each and isn't refused); and each `stored/<stage>`, a stored parameter set's summary, as
  `test-stored-checkpoints` left it (src/ssap_arithmetic/study/stored_checkpoints.py);
- `curves`: each validation result the run saved (`results/[resume-<k>/]<test>-<stage>`, not a
  final, holdout or double-limit one), in stage order, with the episodes counter the run's
  decision log saw when it decided that stage, and each aggregate's value (None when
  undefined). The log is the latest session's, which holds every decision; a result's stage is
  the one it was tested at, so its decision is the one, not refused, that saw one stage fewer.
  A run resumed from a checkpoint before a validation it had saved validates that stage again,
  so two sessions can hold one test at one stage: the curve keeps the latest session's.

`collect(launch_file)` collects each entry of the launch file's ledger that has ended and whose
output is here, into `<collected>/<entry id>`; it skips running entries, entries with no output
here (the paper's runs, whose records ship collected), and runs collected already, so collecting
again is safe. `train` collects after each run, and the tests after testing. A run is written
beside its place, then renamed into it, so a collect that stops leaves no half run behind; one
that fails removes what it wrote beside.

**Later results.** The holdout test runs after a run was collected, and saves
`results/holdout-*` in its output. A run collected already whose output has a
`results/final-*`, `results/holdout-*` or `results/double-limit-*` document, a `double-limit` or
a `stored/*` document its collected run lacks is collected again: built whole beside its
place, and the documents the collected run lacks are then brought into
it, each written beside its place and renamed (`forward`). Nothing it held is rewritten: a
document built again comes out with the same bytes, since it is made from the same documents in
the same way, and one that doesn't (the launch file's `problems` changed since) is refused,
naming it. No folder is removed and replaced: on Windows that fails now and then.
"""

import re
import shutil
import time
from pathlib import Path
from typing import Any

from ssapling.data import RecordStore

from .forward import bring, files, pending
from .launchfile import Problems, load_launch_file
from .ledger import entries

__all__ = ["collect", "collect_run", "curves", "problems_table"]

_FINAL = "results/final-"
_HOLDOUT = "results/holdout-"
_DOUBLE_LIMIT = "results/double-limit-"
_STORED = "stored/"
_KEPT = ("costs", "stages", "double-limit")  # documents kept as the run left them
_RESULT = re.compile(r"^results/(?:resume-(?P<session>\d+)/)?(?P<assessment>.+)-(?P<stage>\d+)$")
_LOG = re.compile(r"^(?:resume-(?P<session>\d+)/)?decisions$")


_TRIES = 5  # of a rename Windows refuses while another program holds the folder


def _rename(beside: Path, to: Path) -> None:
    """Rename the folder `beside` to `to`, trying again when it is refused: on
    Windows a scanner or indexer can hold a new folder for a moment, and the rename then fails
    with PermissionError though nothing is wrong. Up to `_TRIES` tries, waiting 0.1 s longer
    before each; then the error stands."""
    for attempt in range(1, _TRIES + 1):
        try:
            beside.rename(to)
            return
        except PermissionError:
            if attempt == _TRIES:
                raise
            time.sleep(0.1 * attempt)


def collect_run(output: Path, to: Path, problems: Problems | None = None) -> None:
    """Write the collected run of the run output at `output` as a record store at `to` (module
    docstring). A collected run already at `to` gains the documents it lacks, and keeps the rest
    as they are.

    Raises:
        ValueError: A column `problems` declares that none of a final's problems has; or a
            document already at `to` isn't the one the run now gives, naming it.
    """
    source = RecordStore(Path(output))
    names = source.document_names()
    beside = Path(to).with_name(f"{Path(to).name}.tmp")
    shutil.rmtree(beside, ignore_errors=True)  # a collect that stopped part way
    try:
        target = RecordStore(beside)
        for kept in _KEPT:
            if kept in names:
                target.save_document(kept, source.load_document(kept))
        for name in names:
            if name.startswith(_STORED):  # a stored set's summary
                target.save_document(name, source.load_document(name))
            if name.startswith((_FINAL, _HOLDOUT, _DOUBLE_LIMIT)):
                final = source.load_document(name)
                target.save_document(name, {k: v for k, v in final.items() if k != "instances"})
                assessment = name.removeprefix(_FINAL)
                kept_for = () if problems is None else (*problems.finals, *problems.later)
                if problems is not None and name.startswith(_FINAL) and assessment in kept_for:
                    table = problems_table(final, assessment, problems)
                    target.save_document(f"problems/final-{assessment}", table)
                result = name.removeprefix("results/")
                held = problems is not None and result in problems.holdouts
                if problems is not None and name.startswith(_HOLDOUT) and held:
                    table = problems_table(final, result, problems)
                    target.save_document(f"problems/{result}", table)
                again = name.removeprefix(_DOUBLE_LIMIT)
                if (
                    problems is not None
                    and name.startswith(_DOUBLE_LIMIT)
                    and again in problems.double_limit
                ):
                    table = problems_table(final, f"double-limit-{again}", problems, part=True)
                    target.save_document(f"problems/double-limit-{again}", table)
        target.save_document("curves", curves(source))
    except BaseException:
        shutil.rmtree(beside, ignore_errors=True)
        raise
    if not Path(to).exists():
        _rename(beside, Path(to))
        return
    # Collected before: its later results are added, and nothing it holds rewritten.
    built = files(beside)
    added, conflicts = pending(built, to)
    try:
        if conflicts:
            raise ValueError(
                f"the collected run at {to} isn't the start of the one its run now gives in "
                f"{', '.join(conflicts)}"
            )
        bring(built, to, added)
    finally:
        shutil.rmtree(beside, ignore_errors=True)


def problems_table(
    final: dict[str, Any], name: str, problems: Problems, *, part: bool = False
) -> dict[str, Any]:
    """The per-problem table of the final results document `final`, named `name` (module
    docstring). `part`: the document holds only some of a final's problems (the double-limit
    results), so a declared descriptor none of them has is no error.

    Raises:
        ValueError: A declared descriptor or measurement that none of its problems has.
    """
    instances = final["instances"]
    declared = (("descriptor", "descriptors", [] if part else problems.descriptors),
                ("measurement", "values", problems.measurements))  # fmt: skip
    for kind, held, columns in declared:
        for column in columns:
            if not any(column in instance[held] for instance in instances):
                raise ValueError(
                    f"the final {name!r} has no problem with the {kind} {column!r}, which "
                    "`problems` declares"
                )
    return {
        "final": name,
        "ids": [instance["instance_id"] for instance in instances],
        "descriptors": {
            column: [instance["descriptors"].get(column) for instance in instances]
            for column in problems.descriptors
        },
        "measurements": {
            column: [instance["values"][column]["value"] for instance in instances]
            for column in problems.measurements
        },
    }


def curves(store: RecordStore) -> dict[str, Any]:
    """The run's validation curves (module docstring)."""
    names = store.document_names()
    logs = [(int(m["session"] or 0), name) for name in names if (m := _LOG.match(name))]
    decisions = store.load_document(max(logs)[1])["decisions"] if logs else []
    episodes = {
        decision["seen"]["counters"]["stages"] + 1: decision["seen"]["counters"]["episodes"]
        for decision in decisions
        if decision["refused"] is None
    }
    latest: dict[tuple[str, int], tuple[int, str]] = {}  # (assessment, stage): (session, name)
    for name in names:
        found = _RESULT.match(name)
        if found is None or name.startswith((_FINAL, _HOLDOUT, _DOUBLE_LIMIT)):
            continue  # a test's result, not validation's: `holdout-1` ends as a stage would
        key, session = (found["assessment"], int(found["stage"])), int(found["session"] or 0)
        if key not in latest or session > latest[key][0]:
            latest[key] = (session, name)
    points = []
    for (assessment, stage), (_, name) in latest.items():
        aggregates = store.load_document(name)["aggregates"]
        points.append(
            {
                "assessment": assessment,
                "stage": stage,
                "episodes": episodes.get(stage),
                "aggregates": {key: value["value"] for key, value in aggregates.items()},
            }
        )
    return {"points": sorted(points, key=lambda point: point["stage"])}


def collect(launch_file: str | Path) -> dict[str, list[str]]:
    """Collect the launch file's runs that ended here (module docstring): the ids collected,
    and those skipped as running, with no output here, or already collected.

    Raises:
        ConfigError: The launch file is malformed.
        ValueError: A collected run conflicts with what its run now gives (`collect_run`).
    """
    contents = load_launch_file(launch_file)
    outputs, collected = Path(contents.outputs), Path(contents.collected)
    ledger = Path(contents.ledger)
    found: dict[str, list[str]] = {"collected": [], "running": [], "no_output": [], "already": []}
    for entry in entries(ledger) if ledger.is_dir() else []:
        identity = entry["id"]
        if entry["status"] == "running":
            found["running"].append(identity)
        elif not (outputs / identity / "manifest.json").is_file():
            found["no_output"].append(identity)
        else:
            output, kept = outputs / identity, collected / identity
            wrote = not kept.exists() or _gained(output, kept, contents.problems)
            if wrote:
                collected.mkdir(parents=True, exist_ok=True)
                collect_run(output, kept, contents.problems)
            found["collected" if wrote else "already"].append(identity)
    return found


def _gained(output: Path, kept: Path, problems: Problems | None) -> bool:
    """Whether the run output holds a final, holdout or double-limit results document, a
    `double-limit` or a stored set's summary that the collected run at `kept` lacks, or the
    source of a per-problem table `problems` declares that it lacks."""
    held = RecordStore(kept).document_names()
    declared = set()
    if problems is not None:
        declared = {
            *(f"problems/final-{name}" for name in (*problems.finals, *problems.later)),
            *(f"problems/{name}" for name in problems.holdouts),
            *(f"problems/double-limit-{name}" for name in problems.double_limit),
        }
    for name in RecordStore(output).document_names():
        table = "problems/" + name.removeprefix("results/")
        if (
            name.startswith((_FINAL, _HOLDOUT, _DOUBLE_LIMIT, _STORED)) or name == "double-limit"
        ) and (name not in held or (table in declared and table not in held)):
            return True
    return False
