"""A design's status: how far its runs have got, from its design and its ledgers alone. It
writes nothing.

    status(design_file, [ledger])   # each wave's counts, and what needs a person

Each run has one state, from its entries: `done` if an entry ended completed or
phase_budget and isn't invalidated (the launcher's rule); else `invalidated` if a done entry was
invalidated, or a running one (the launcher never resumes it, so it isn't running); else
`running` if an entry is running; else `failed` if an entry failed; else `not started`. A
ledger folder that doesn't exist yet has no entries. Two done entries for one run are listed as
`twice`: the per-run records refuse them until one is invalidated.

`each` lists every run once, in the design's order, for the search's `plan` to read what is
left: its key (`design.run_key`), its configuration,
run and wave, its state, and its entries' ids in start order.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .design import Run, load_design, run_key
from .ledger import entries

__all__ = ["STATES", "status"]

STATES = ("done", "invalidated", "running", "failed", "not started")
_DONE = ("completed", "phase_budget")


def status(design: Path, ledgers: Sequence[Path]) -> dict[str, Any]:
    """The design's progress from `ledgers` (module docstring).

    Raises:
        ConfigError: The design is malformed.
        ValueError: An entry differs between two ledgers (`ledger.entries`).
    """
    plan = load_design(Path(design))
    found = entries(*[Path(ledger) for ledger in ledgers if Path(ledger).is_dir()])
    by_run_key: dict[str, list[dict[str, Any]]] = {}
    for entry in found:
        key = run_key(entry["configuration"], entry["run"])
        by_run_key.setdefault(key, []).append(entry)
    waves: list[dict[str, Any]] = [
        {"wave": number, "runs": [first, last], **dict.fromkeys(STATES, 0)}
        for number, (first, last) in enumerate(plan.waves, start=1)
    ]
    running, failed, twice, each = [], [], [], []
    for planned in plan.all_runs():
        key = run_key(planned.configuration, planned.run)
        own = by_run_key.get(key, [])  # in start order, as `entries` gives them
        state = _state(own)
        waves[planned.wave - 1][state] += 1
        each.append(
            {
                "key": key,
                "configuration": planned.configuration,
                "run": planned.run,
                "wave": planned.wave,
                "state": state,
                "entries": [e["id"] for e in own],
            }
        )
        if state == "running":
            entry = [e for e in own if e["status"] == "running"][-1]
            running.append({**_named(planned, entry), "started": entry["started"]})
        elif state == "failed":
            entry = [e for e in own if e["status"] == "failed"][-1]
            failed.append({**_named(planned, entry), "outcome": entry["outcome"]})
        done = [e for e in own if _counted(e)]
        if len(done) > 1:
            twice.append(
                {
                    "configuration": planned.configuration,
                    "run": planned.run,
                    "entries": [e["id"] for e in done],
                }
            )
    return {
        "design": str(design),
        "runs": len(plan.all_runs()),
        "waves": waves,
        "running": running,
        "failed": failed,
        "twice": twice,
        "each": each,
    }


def _counted(entry: Mapping[str, Any]) -> bool:
    return entry["status"] in _DONE and entry["invalidation"] is None


def _state(own: Sequence[Mapping[str, Any]]) -> str:
    """A run's state from its entries (module docstring)."""
    if any(_counted(e) for e in own):
        return "done"
    if any(
        e["status"] in _DONE or (e["status"] == "running" and e["invalidation"] is not None)
        for e in own
    ):  # a done entry here is an invalidated one; so is a running one the launcher won't resume
        return "invalidated"
    if any(e["status"] == "running" for e in own):
        return "running"
    if any(e["status"] == "failed" for e in own):
        return "failed"
    return "not started"


def _named(planned: Run, entry: Mapping[str, Any]) -> dict[str, Any]:
    return {"configuration": planned.configuration, "run": planned.run, "entry": entry["id"]}
