"""The launcher: it decides which runs are trained, and writes each one's ledger entry before
it starts.

`launch` runs a design's runs that aren't done, so launching again is always safe:

    launch(design_file, run, ledger=Path("ledger"), outputs=Path("outputs"), machine=record,
           runs=(1, 3))                          # wave 1; runs=None for every run

For each run in the run range (and in `configurations`, and the `run_keys` named, when
given), in the design's order:

1. claim it: create `<ledger>/locks/<key>.lock` exclusively (its key: `design.run_key`),
   or skip it if another launcher holds it. A lock is never broken; after a hard crash a person
   removes it;
2. skip it if it is done: an entry for it ended completed or phase_budget, not invalidated;
3. resume its running entry (its training stopped: Ctrl+C, or a crash whose lock was removed),
   recording the interruption; otherwise start a new entry. An invalidated entry is never
   resumed (a run invalidated by an external fault is run again from the start with the same
   seed, and both attempts stay in the record): a new entry is started, so the run has the same
   seed and sub-seeds and its own, empty output, and the invalidated entry stays as it is;
4. call `run(planned, sub_seeds, <outputs>/<entry id>)`, and end the entry with the ending it
   returns, `end`'s arguments. A run that raises is ended failed, and the launch stops;
5. release the lock, however the run ended.

The run function is the caller's (the paper's, or the search's): it builds the SSAPling run, and
resumes it when its output already holds it. `ending` gives a curriculum run's ending.

The ledger's `.gitignore` names `locks/`, so a lock left by a crash is never committed.

**Named runs.** `launch(..., run_keys=[key, ...])` has exactly the runs with those keys, in the
design's order, and everything above still holds for each (claimed, skipped if done, resumed if
stopped): the `train` command launches its runs one at a time so. `chosen` refuses, before
anything is written: a key that is none of the design's, and a key the launch's run range or
configurations leave out. So every key a launch accepts is run, or skipped as done or held.

**Held locks.** A launch releases its own locks, so any lock still in `locks/` when it ends is
another's: a live process's, or one a hard stop left behind. `held` lists them, as their holders
wrote them, for the `train` command to name; it breaks none.
"""

import json
import os
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ssapling.train import RunContext

from ssap_arithmetic.train.curriculum import CurriculumController, restored

from .design import Design, Run, load_design, run_key
from .ledger import end, entries, interrupted, start

__all__ = ["RunFunction", "chosen", "ending", "held", "launch"]

RunFunction = Callable[[Run, dict[str, int], Path], Mapping[str, Any]]
"""A run function: given a planned run, its sub-seeds and its output directory, it trains the
run and returns how it ended, as `ledger.end`'s keyword arguments."""

_DONE = ("completed", "phase_budget")
_IGNORED = "locks/\n"  # the ledger's .gitignore


def launch(
    design: Path,
    run: RunFunction,
    *,
    ledger: Path,
    outputs: Path,
    machine: Mapping[str, Any],
    runs: tuple[int, int] | None = None,
    configurations: Sequence[Mapping[str, str]] | None = None,
    run_keys: Sequence[str] | None = None,
) -> list[Path]:
    """Train each run of the design file at `design` that isn't done (module docstring),
    and return the entries it started or resumed, in order.

    Args:
        design: The design file.
        run: The run function.
        ledger: The ledger directory, shared by every launch of the design; its locks are in
            its `locks/`.
        outputs: Where each run writes, in a directory named by its entry's id.
        machine: The machine record each new entry holds.
        runs: The first and last run to launch; a wave is its run range. None: every run.
        configurations: Only these configurations. None: every one.
        run_keys: Only the runs with these keys. None: every one.

    Raises:
        ValueError: The run range, a configuration or a named run isn't the design's
            (`chosen`). Nothing is written. Or a run raised: then the error is raised as it is,
            once its entry is ended failed.
        ConfigError: The design is malformed.
    """
    design, ledger, outputs = Path(design), Path(ledger), Path(outputs)
    plan = load_design(design)
    picked = chosen(plan, runs, configurations, run_keys)
    locks = ledger / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    ignored = ledger / ".gitignore"
    if not ignored.exists():
        ignored.write_text(_IGNORED, encoding="utf-8")
    launched = []
    for planned in picked:
        lock = _claim(locks, planned)
        if lock is None:
            continue
        try:
            entry = _entry(ledger, plan, planned, machine)
            if entry is not None:
                launched.append(entry)
                _run(run, planned, plan.sub_seeds(planned), entry, outputs)
        finally:
            lock.unlink(missing_ok=True)
    return launched


def ending(controller: CurriculumController, context: RunContext) -> dict[str, Any]:
    """The ledger's ending (`end`'s arguments) for a run whose training `controller` decided,
    once it has ended: the last unit is the stage, its reason the outcome, and its best's
    snapshot, which the unit's end restored, the checkpoint (None when it restored nothing and
    kept its latest state). Training that ended at a unit's cap (its reason "budget") is
    phase_budget, with that unit as the phase.

    Raises:
        ValueError: Training hasn't ended.
    """
    units = controller.settings.units
    if controller.unit < len(units):
        raise ValueError(
            f"training hasn't ended: unit {units[controller.unit].name!r} is still to run"
        )
    last = controller.outcomes[-1]
    unit, reason = last["unit"], last["reason"]
    capped = reason == "budget"
    checkpoint = context.read(f"best-{unit}")["snapshot"] if restored(last) else None
    return {
        "status": "phase_budget" if capped else "completed",
        "phase": unit if capped else None,
        "stage": unit,
        "outcome": reason,
        "checkpoint": checkpoint,  # the controller's best-<unit>; None: the latest state, kept
    }


def chosen(
    plan: Design,
    runs: tuple[int, int] | None = None,
    configurations: Sequence[Mapping[str, str]] | None = None,
    run_keys: Sequence[str] | None = None,
) -> list[Run]:
    """The design's runs in the run range and the configurations, in its order; with
    `run_keys`, those of them with these keys (module docstring).

    Raises:
        ValueError: The run range or a configuration isn't the design's; or a key is none of
            the design's runs, or the run range or the configurations leave a keyed run out.
    """
    first, last = runs if runs is not None else (1, plan.runs)
    if not 1 <= first <= last <= plan.runs:
        raise ValueError(f"runs {first} to {last} aren't a range within runs 1 to {plan.runs}")
    known = plan.configurations()
    wanted = known if configurations is None else [dict(c) for c in configurations]
    for configuration in wanted:
        if configuration not in known:
            raise ValueError(f"the design has no configuration {configuration}")
    picked = [e for e in plan.all_runs() if first <= e.run <= last and e.configuration in wanted]
    if run_keys is None:
        return picked
    keys = list(dict.fromkeys(run_keys))  # each once
    by_key = {run_key(e.configuration, e.run): e for e in plan.all_runs()}
    unknown = [key for key in keys if key not in by_key]
    if unknown:
        raise ValueError(f"the design has no run with the key {', '.join(unknown)}")
    left_out = [by_key[key] for key in keys if by_key[key] not in picked]
    if left_out:
        named = [f"{' '.join(e.configuration.values())} run {e.run}" for e in left_out]
        raise ValueError(f"the launch's run range or configurations leave out {', '.join(named)}")
    return [e for e in picked if run_key(e.configuration, e.run) in keys]


def held(ledger: Path) -> list[dict[str, Any]]:
    """Each lock in the ledger's `locks/`, by path: its configuration, run, pid and claimed time
    as its holder wrote them, and `path` (module docstring). None in a ledger not made."""
    locks = Path(ledger) / "locks"
    found = sorted(locks.glob("*.lock")) if locks.is_dir() else []
    return [{**json.loads(lock.read_text(encoding="utf-8")), "path": str(lock)} for lock in found]


def _claim(locks: Path, planned: Run) -> Path | None:
    """The lock on `planned`, claimed; None if another launcher holds it."""
    identity = {"configuration": planned.configuration, "run": planned.run}
    lock = locks / f"{run_key(planned.configuration, planned.run)}.lock"
    holder = {**identity, "pid": os.getpid()}
    try:
        with lock.open("x", encoding="utf-8") as file:  # exclusive: fails if it exists
            json.dump({**holder, "claimed": datetime.now(UTC).isoformat(timespec="seconds")}, file)
    except FileExistsError:
        return None
    return lock


def _entry(ledger: Path, plan: Design, planned: Run, machine: Mapping[str, Any]) -> Path | None:
    """With `planned` claimed: None if it is done; else its running entry, resumed, or a new
    one."""
    own = [
        e
        for e in entries(ledger)
        if e["configuration"] == planned.configuration and e["run"] == planned.run
    ]
    if any(e["status"] in _DONE and e["invalidation"] is None for e in own):
        return None
    running = [e for e in own if e["status"] == "running" and e["invalidation"] is None]
    if running:  # its launch stopped before the run ended: the same run goes on
        entry = ledger / f"{running[-1]['id']}.json"
        interrupted(entry, "resumed: its launch stopped before the run ended")
        return entry
    return start(ledger, planned, sub_seeds=plan.sub_seeds(planned), machine=machine)


def _run(
    run: RunFunction, planned: Run, sub_seeds: dict[str, int], entry: Path, outputs: Path
) -> None:
    """Train the run and end its entry; a run that raises is ended failed, and re-raised.
    A KeyboardInterrupt leaves the entry running, for the next training to resume."""
    try:
        finished = run(planned, sub_seeds, outputs / entry.stem)
    except Exception as error:
        outcome = f"{type(error).__name__}: {error}"
        end(entry, "failed", stage=None, outcome=outcome, checkpoint=None)
        raise
    end(entry, **finished)
