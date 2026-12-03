"""Running checks on a subject: `diagnose`, which a run's guards call (train/guards.py)."""

import dataclasses
from typing import Any

from . import registry
from .reports import Report


def diagnose(subject: str, target: Any, *, check: str | None = None) -> list[Report]:
    """Run every check on `subject`, or just `check`, against `target`; their reports, in order.

    A check that raises, or returns something other than a report, gives a problem naming it,
    and the remaining checks still run.

    Raises:
        ValueError: `subject` has no checks, or `check` is not one of them.
    """
    checks = registry.REGISTRY
    names = checks.checks_for(subject)
    if not names:
        raise ValueError(f"no checks are registered for {subject!r}")
    if check is not None:
        if check not in names:
            raise ValueError(
                f"{check!r} is not a check on {subject!r}; its checks: {', '.join(names)}"
            )
        names = [check]
    return [
        dataclasses.replace(_run(checks.checks.get(name), target), check=name) for name in names
    ]


def _run(function: registry.Check, target: Any) -> Report:
    try:
        result = function(target)
    except Exception as error:  # reported as a problem with the check, so the rest still run
        message = (str(error).splitlines() or [""])[0]
        return Report.problem(f"The check itself failed: {type(error).__name__}: {message}")
    if not isinstance(result, Report):
        return Report.problem(f"The check returned {result!r}, not a report.")
    return result
