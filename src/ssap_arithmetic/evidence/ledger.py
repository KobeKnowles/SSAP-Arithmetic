"""The run ledger: it records every training run ever started. The launcher writes an entry
before each run and reads the ledger to skip completed runs; the per-run records' builder reads
it.

A ledger is a directory with one JSON file per start, named by a random id, so two starts never
write the same file, and ledgers merge by being read together:

    entry = start(ledger, planned, sub_seeds=design.sub_seeds(planned), machine=record)
    interrupted(entry, "stopped")               # resumed: still running, one run
    end(entry, "completed", stage="band 3", outcome="patience expired", checkpoint="best",
        resources={"device": "cpu", "wall_clock_seconds": 61.2, "peak_memory_bytes": None})
    invalidate(entry, fault, reason, predeclared=faults)  # beside the status, which it keeps
    restarted(entry, by, reason)                # a failed attempt, one run with `by`
    entries(ledger_a, ledger_b)                 # every entry once, by start time, then id

A restart records that a failed attempt was started again as a later, done entry of the same
run in the same ledger, and counts as that one run: `restart: {by, reason, at, was}`, `was` the
invalidation it replaces (kept, so the entry loses nothing it said), and the invalidation
cleared. An entry never restarted has
no `restart` key.

Each write replaces the entry's file whole (written beside it, then renamed), so a crash
mid-write leaves the entry as it was, never half of it.
"""

import json
import uuid
from collections.abc import Collection, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .design import Run

__all__ = ["end", "entries", "interrupted", "invalidate", "restarted", "start"]

_ENDINGS = ("completed", "failed", "phase_budget")  # a run is "running" until one of these


def start(
    ledger: Path, planned: Run, *, sub_seeds: Mapping[str, int], machine: Mapping[str, Any]
) -> Path:
    """Write a new entry for `planned`, about to start, in the directory `ledger` (made if it
    isn't there), and return the entry's path. A start never replaces an entry.

    `machine` is plain data describing where the run is, as the paper's launcher gives it.
    """
    ledger = Path(ledger)
    ledger.mkdir(parents=True, exist_ok=True)
    identity = uuid.uuid4().hex
    path = ledger / f"{identity}.json"
    _write(
        path,
        {
            "id": identity,
            "configuration": dict(planned.configuration),
            "run": planned.run,
            "wave": planned.wave,
            "seed": planned.seed,
            "sub_seeds": dict(sub_seeds),
            "machine": dict(machine),
            "started": _now(),
            "status": "running",
            "interruptions": [],
            "ended": None,
            "stage": None,
            "outcome": None,
            "checkpoint": None,
            "phase": None,
            "resources": None,
            "invalidation": None,
        },
    )
    return path


def end(
    entry: Path,
    status: str,
    *,
    stage: str | None,
    outcome: str,
    checkpoint: str | None,
    phase: str | None = None,
    resources: Mapping[str, Any] | None = None,
) -> None:
    """Record how the run of the running entry at `entry` ended: `status` (completed, failed, or
    phase_budget with its `phase`), the stage it reached, its stopping outcome and its selected
    checkpoint; and the run's `resources` as the run function measured them (its device,
    wall-clock seconds and peak memory), when it gives them.

    Raises:
        ValueError: The entry has ended already; the status is unknown; a phase_budget ending
            has no phase, or another ending has one. The entry is left as it was.
    """
    recorded = _read(entry)
    if recorded["status"] != "running":
        raise ValueError(
            f"entry {recorded['id']} has ended already ({recorded['status']}); an entry ends once"
        )
    if status not in _ENDINGS:
        endings = f"{', '.join(_ENDINGS[:-1])} or {_ENDINGS[-1]}"
        raise ValueError(f"unknown status {status!r}; a run ends {endings}")
    if status == "phase_budget" and phase is None:
        raise ValueError("a run that ended phase_budget needs its phase")
    if status != "phase_budget" and phase is not None:
        raise ValueError(f"only a run that ended phase_budget has a phase; this one ended {status}")
    recorded |= {
        "status": status,
        "ended": _now(),
        "stage": stage,
        "outcome": outcome,
        "checkpoint": checkpoint,
        "phase": phase,
        "resources": None if resources is None else dict(resources),
    }
    _write(entry, recorded)


def interrupted(entry: Path, reason: str) -> None:
    """Record that the running entry's run was interrupted, and resumed: it stays running, as
    one run.

    Raises:
        ValueError: The entry has ended. It is left as it was.
    """
    recorded = _read(entry)
    if recorded["status"] != "running":
        raise ValueError(
            f"entry {recorded['id']} has ended ({recorded['status']}); only a running entry is "
            "interrupted"
        )
    recorded["interruptions"].append({"at": _now(), "reason": reason})
    _write(entry, recorded)


def invalidate(entry: Path, fault: str, reason: str, *, predeclared: Collection[str]) -> None:
    """Record that `fault`, one of the `predeclared` faults, invalidates the entry's run, with
    the reason. The invalidation sits beside the status, which it keeps.

    Raises:
        ValueError: The fault isn't predeclared, or the entry is invalidated already. It is left
            as it was.
    """
    recorded = _read(entry)
    if fault not in predeclared:
        listed = ", ".join(repr(f) for f in predeclared) or "none"
        raise ValueError(
            f"fault {fault!r} is not predeclared (predeclared: {listed}); only a predeclared "
            "fault invalidates a run"
        )
    if recorded["invalidation"] is not None:
        raise ValueError(
            f"entry {recorded['id']} is invalidated already ({recorded['invalidation']['fault']})"
        )
    recorded["invalidation"] = {"fault": fault, "reason": reason, "at": _now()}
    _write(entry, recorded)


def restarted(entry: Path, by: Path, reason: str) -> None:
    """Record that the failed entry at `entry` was started again as the entry at `by`, and counts
    as that one run, with the reason (module docstring).

    Raises:
        ValueError: The entry didn't end failed, or is restarted already; `by` is the entry
            itself, is in another ledger folder, isn't done (completed or phase_budget), is of
            another configuration, run or seed, or started before it. Both are left as they were.
    """
    entry, by = Path(entry), Path(by)
    recorded, again = _read(entry), _read(by)
    name = recorded["id"]
    if recorded["status"] != "failed":
        raise ValueError(
            f"entry {name} ended {recorded['status']}; only a failed entry is restarted"
        )
    if recorded.get("restart") is not None:
        raise ValueError(f"entry {name} is restarted already (as {recorded['restart']['by']})")
    if again["id"] == name:
        raise ValueError(f"entry {name} can't be its own restart")
    if by.parent.resolve() != entry.parent.resolve():
        raise ValueError(
            f"entry {again['id']} is in another ledger folder ({by.parent}); a restart is in its "
            "attempt's ledger"
        )
    if again["status"] not in ("completed", "phase_budget"):
        raise ValueError(
            f"entry {again['id']} ended {again['status']}; a restart is a done entry (completed "
            "or phase_budget)"
        )
    if (again["configuration"], again["run"], again["seed"]) != (
        recorded["configuration"], recorded["run"], recorded["seed"]
    ):  # fmt: skip
        raise ValueError(
            f"entry {again['id']} is another run (its configuration, run number or seed differs "
            f"from {name}'s); a restart has the attempt's"
        )
    if again["started"] < recorded["started"]:
        raise ValueError(
            f"entry {again['id']} started before entry {name}; a restart starts after its attempt"
        )
    recorded["restart"] = {
        "by": again["id"],
        "reason": reason,
        "at": _now(),
        "was": recorded["invalidation"],
    }
    recorded["invalidation"] = None
    _write(entry, recorded)


def entries(*ledgers: Path) -> list[dict[str, Any]]:
    """Every entry in `ledgers` (one per round, say), once each, by start time and then id.

    Raises:
        ValueError: A ledger doesn't exist, or an entry in two ledgers differs between them.
    """
    found: dict[str, dict[str, Any]] = {}
    for ledger in map(Path, ledgers):
        if not ledger.is_dir():
            raise ValueError(f"no ledger at {ledger}")
        for path in ledger.glob("*.json"):
            entry = _read(path)
            if found.setdefault(entry["id"], entry) != entry:
                raise ValueError(
                    f"entry {entry['id']} differs between two ledgers; one of them is {ledger}"
                )
    return sorted(found.values(), key=lambda e: (e["started"], e["id"]))


def _now() -> str:
    # To the microsecond: runs started within one second must keep their start order.
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _read(path: Path) -> dict[str, Any]:
    entry: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return entry


def _write(path: Path, entry: Mapping[str, Any]) -> None:
    """Replace the file at `path` whole: write it beside, then rename it into place."""
    path = Path(path)
    beside = path.with_name(f"{path.name}.tmp")
    beside.write_bytes((json.dumps(entry, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    beside.replace(path)
