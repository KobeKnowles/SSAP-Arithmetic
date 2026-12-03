"""The launch file: one design's runs on this machine. The `train`, `status`, `test-holdout`
and `test-stored-checkpoints` commands read it.

    run: ssap_arithmetic.study.run:paper_run      # MODULE:NAME, a factory: settings -> run function
    settings: configs/baseline/run.yaml      # a file, or the settings themselves
    design: configs/baseline/design.yaml
    ledger: records/baseline/ledger          # one entry per run started
    outputs: outputs/baseline                # <outputs>/<entry id>, each run's whole output
    collected: records/collected             # what the analysis reads of each run
    runs: [1, 3]                             # optional: a run range (a wave); all if absent
    configurations: []                       # optional: only these; all if empty
    problems:                                # optional: the per-problem tables collect keeps
      finals: [in-range, longer-length]
      descriptors: [lengths, group]
      measurements: [exact, steps]

`prepare_launch(path)` checks everything before anything is written: the file, the design, the
run range, the configurations and the runs named by key (the launcher's `chosen`), then
imports the factory and calls it on the settings, with the machine's `device` and `workers`
when given. Calling the result launches. Each new entry's machine record is the Python version.

`selected` picks a design's runs by configuration file, operation and run number, the
`train` command's selectors; `train` trains each one that isn't done, one after another, and
collects the launch file's runs after each (`collect`), so a run's record is kept as soon as it
ends.
"""

import json
import platform
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ssapling.core import load_config, load_named, setting, validate_settings

from .design import Design, Run, load_design, run_key
from .launcher import RunFunction, chosen, held, launch
from .status import status

__all__ = [
    "LaunchFile",
    "PreparedLaunch",
    "Problems",
    "label",
    "load_launch_file",
    "machine_record",
    "prepare_launch",
    "selected",
    "train",
]


@dataclass(frozen=True)
class Problems:
    """The per-problem tables kept of a run: for each of `finals`, each problem's id, these
    descriptors and these measurements. The analysis file repeats it."""

    finals: list[str] = setting(min_length=1, description="The tests a table is kept for.")
    descriptors: list[str] = setting(description="The descriptors kept of each problem.")
    measurements: list[str] = setting(description="The measurements kept of each problem.")
    holdouts: list[str] = setting(
        default_factory=list,
        description=(
            "The holdout results (results/<name>, such as holdout-1) a table is kept for too, "
            "once a run has them."
        ),
    )
    double_limit: list[str] = setting(
        default_factory=list,
        description=(
            "The double-limit results (results/double-limit-<name>: a test's problems that ran "
            "out of steps, run again) a table is kept for, when a run has them."
        ),
    )
    later: list[str] = setting(
        default_factory=list,
        description=(
            "Tests (results/final-<name>) a table is kept for where a run has them, never "
            "refused without (such as the main agents' tests on the redesign's draw)."
        ),
    )


@dataclass(frozen=True)
class LaunchFile:
    """A launch file's contents."""

    run: str = setting(
        min_length=1, description="The factory, as MODULE:NAME: given the settings, the run."
    )
    settings: dict[str, Any] | str = setting(
        description="The factory's settings, or the YAML file holding them."
    )
    design: str = setting(min_length=1, description="The design file.")
    ledger: str = setting(min_length=1, description="The ledger folder: one entry per run.")
    outputs: str = setting(min_length=1, description="Where each run writes its whole output.")
    collected: str = setting(
        min_length=1, description="Where what the analysis reads of each run is kept."
    )
    runs: tuple[int, int] | None = setting(
        None, description="The first and last run to train (a wave). None: every run."
    )
    configurations: list[dict[str, str]] = setting(
        default_factory=list, description="Only these configurations. Empty: every one."
    )
    problems: Problems | None = setting(
        None, description="The per-problem tables kept of each run. None: none."
    )


def load_launch_file(path: str | Path) -> LaunchFile:
    """The launch file at `path`, its fields checked.

    Raises:
        ConfigError: It is malformed, naming every problem.
    """
    return validate_settings(LaunchFile, load_config(Path(path)))


def machine_record() -> dict[str, Any]:
    """The machine record of a new entry: the Python version."""
    return {"python": platform.python_version()}


@dataclass(frozen=True)
class PreparedLaunch:
    """A launch file checked and its run function made: everything before the launch."""

    path: Path
    contents: LaunchFile
    run: RunFunction
    run_keys: Sequence[str] | None = None

    def __call__(self) -> list[Path]:
        """Launch it (the launcher's `launch`); the entries it started or resumed."""
        contents = self.contents
        return launch(
            Path(contents.design),
            self.run,
            ledger=Path(contents.ledger),
            outputs=Path(contents.outputs),
            machine=machine_record(),
            runs=contents.runs,
            configurations=contents.configurations or None,
            run_keys=self.run_keys,
        )


def prepare_launch(
    path: str | Path,
    run_keys: Sequence[str] | None = None,
    *,
    device: str | None = None,
    workers: int | None = None,
) -> PreparedLaunch:
    """The launch file at `path`, checked with the keys of its `run_keys` (None: every one),
    with its factory called on its settings, on `device` with `workers` (None: the factory's
    own).

    Raises:
        ConfigError: The launch file, or the factory's settings, are malformed.
        ValueError: The run range, a configuration or a named run isn't the design's (the
            launcher's `chosen`), or the factory can't be imported.
    """
    contents = load_launch_file(path)
    chosen(load_design(contents.design), contents.runs, contents.configurations or None,
           run_keys)  # fmt: skip
    factory = load_named(contents.run, "run function factory")
    given = contents.settings
    settings = load_config(Path(given)) if isinstance(given, str) else given
    made = factory(settings, device=device, workers=workers)
    return PreparedLaunch(Path(path), contents, made, run_keys)


def selected(
    design: Design,
    configuration: str | None = None,
    operation: str | None = None,
    run: int | None = None,
) -> list[Run]:
    """The design's runs of the configuration file named `configuration` (its name
    without the suffix, such as `5x5-view`), on `operation`, with run number `run`, in the
    design's order; a selector that is None picks every one.

    Raises:
        ValueError: A selector the design has no run for, naming what it has.
    """
    found = design.all_runs()
    for what, given in (("configuration", configuration), ("operation", operation), ("run", run)):
        if given is None:
            continue
        have = list(dict.fromkeys(_selector(e, what) for e in found))
        found = [e for e in found if _selector(e, what) == given]
        if not found:
            names = ", ".join(str(h) for h in have if h is not None) or "none"
            raise ValueError(f"the design has no {what} {given!r} here; it has {names}")
    return found


def _selector(planned: Run, what: str) -> str | int | None:
    """The run's value of the selector `what`: its configuration file's name, its operation or
    its run number."""
    if what == "configuration":
        return planned.name
    if what == "operation":
        return planned.configuration.get("operation")
    return planned.run


def label(planned: Run) -> str:
    """How the commands name a run: its configuration file's name (or its levels), operation and
    run number."""
    levels = dict(planned.configuration)
    operation = levels.pop("operation", None)
    name = planned.name or " ".join(levels.values())
    return f"{name}, {operation}, run {planned.run}"


def train(prepared: PreparedLaunch, runs: Sequence[Run], say: Callable[[str], None]) -> None:
    """Train each of `runs` that isn't done, one after another (the launcher's `launch`,
    each by its key), and after each collect the launch file's runs that have ended (`collect`),
    so a run's record is kept as soon as it ends. `say` is told what happens to each: done
    already; trained, or resumed (`status`'s `running`), and how it ended; or held by another
    process's lock.

    Raises:
        Exception: A run's own error, once its entry is ended failed and the runs collected.
    """
    from .collect import collect  # collect reads the launch file too

    ledger = Path(prepared.contents.ledger)
    each = status(Path(prepared.contents.design), [ledger])["each"]
    states = {item["key"]: item["state"] for item in each}
    for planned in runs:
        key = run_key(planned.configuration, planned.run)
        if states[key] == "done":
            say(f"{label(planned)}: done already, in {ledger}")
            continue
        say(f"{label(planned)}: {'resuming' if states[key] == 'running' else 'training'}")
        try:
            launched = replace(prepared, run_keys=[key])()
        except Exception:
            collect(prepared.path)
            raise
        if not launched:
            locks = [lock for lock in held(ledger) if Path(lock["path"]).stem == key]
            if locks:
                lock = locks[0]
                say(f"{label(planned)}: held by process {lock['pid']} since "
                    f"{lock['claimed']} ({lock['path']}); if no training is running, delete "
                    "the lock and train again")  # fmt: skip
            else:
                say(f"{label(planned)}: done already, in {ledger}")
            continue
        entry = json.loads(launched[0].read_text(encoding="utf-8"))
        found = collect(prepared.path)
        kept = "recorded" if entry["id"] in found["collected"] else "not recorded"
        say(f"{label(planned)}: {entry['status']} ({entry['outcome']}), entry {entry['id']}, "
            f"{kept} in {prepared.contents.collected}")  # fmt: skip
