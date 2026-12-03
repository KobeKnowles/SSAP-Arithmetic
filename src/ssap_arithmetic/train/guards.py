"""The diagnose stage and guards.

`diagnose` runs registered diagnostic checks inside a run. Each entry names a subject, its
settings and, optionally, one of its checks; the subject is built from its settings: for a run,
its files, such as its access log. Every report is saved as the store document
`diagnostics/<stage>`, beside `checkpoints/<stage>`, and each check's verdict is published as
`diagnose`. Then a check listed in `guards` whose report says problem stops the run: the stage
raises `GuardError`, naming the check and its finding. A check that isn't a guard only reports.
The paper's guards are in configs/shared/guards.yaml.

Before the run, an unknown subject, a check that isn't one of its subject's, subject settings the
subject refuses, and a guard the stage doesn't run are refused.
"""

import asyncio
from dataclasses import dataclass
from typing import Any

from ssapling.core import setting
from ssapling.train import RunContext

import ssap_arithmetic.diagnostics.checks  # noqa: F401  (registers the checks)
from ssap_arithmetic.diagnostics.registry import REGISTRY
from ssap_arithmetic.diagnostics.reports import Report, saved_report
from ssap_arithmetic.diagnostics.run import diagnose

__all__ = ["Diagnose", "DiagnoseSettings", "Diagnosis", "GuardError"]


class GuardError(RuntimeError):
    """A check listed as a guard said problem, so the run stops."""


@dataclass(frozen=True)
class Diagnosis:
    """One subject to diagnose."""

    subject: str = setting(min_length=1, description="The registered diagnostic subject.")
    settings: dict[str, Any] = setting(
        default_factory=dict, description="Its settings, from which the subject is built."
    )
    check: str | None = setting(None, description="One of its checks. None: every one.")


@dataclass(frozen=True)
class DiagnoseSettings:
    """Settings for the diagnose stage."""

    checks: list[Diagnosis] = setting(min_length=1, description="The subjects to diagnose.")
    guards: list[str] = setting(
        default_factory=list,
        description=(
            "The checks that stop the run when they say problem; each must be among those run. "
            "The paper's are in configs/shared/guards.yaml."
        ),
    )


class Diagnose:
    """Diagnoses the run, saves the reports, and stops it on a guard's problem (module
    docstring)."""

    Settings = DiagnoseSettings
    requires = ("store",)
    publishes = ("diagnose",)

    def __init__(self, config: DiagnoseSettings) -> None:
        self.config = config

    def check(self, context: RunContext) -> None:
        run: list[str] = []  # the checks the stage runs
        for entry in self.config.checks:
            if entry.subject not in REGISTRY.subjects:
                raise ValueError(
                    f"no diagnostic subject {entry.subject!r}; the subjects are "
                    f"{', '.join(REGISTRY.subjects.names())}"
                )
            names = REGISTRY.checks_for(entry.subject)
            if entry.check is not None and entry.check not in names:
                raise ValueError(
                    f"{entry.check!r} is not a check on {entry.subject!r}; its checks: "
                    f"{', '.join(names)}"
                )
            REGISTRY.subjects.validate(entry.subject, entry.settings or None)
            run += names if entry.check is None else [entry.check]
        unrun = [guard for guard in self.config.guards if guard not in run]
        if unrun:
            raise ValueError(
                f"guards {', '.join(unrun)}: not among the checks this stage runs "
                f"({', '.join(run)})"
            )

    async def run(self, context: RunContext) -> None:
        # In a thread: a check may run its own event loop (asyncio.run), as the assessment checks
        # do, and it can't inside the run's (as with learn_from_teacher's demonstrations).
        reports = await asyncio.to_thread(self._diagnose)
        document = {
            "reports": [{"subject": subject, **saved_report(report)} for subject, report in reports]
        }
        name = context.output_name(f"diagnostics/{context.counters['stages']}")
        context.components["store"].save_document(name, document)
        context.publish("diagnose", {report.check: report.verdict for _, report in reports})
        stopped = [
            report
            for _, report in reports
            if report.check in self.config.guards and report.verdict == "problem"
        ]
        if stopped:
            raise GuardError(
                "; ".join(
                    f"guard {report.check} says problem: {report.finding}" for report in stopped
                )
            )

    def _diagnose(self) -> list[tuple[str, Report]]:
        """Each subject built from its settings and diagnosed: its reports, with the subject."""
        reports: list[tuple[str, Report]] = []
        for entry in self.config.checks:
            target = REGISTRY.build(entry.subject, entry.settings or None)
            found = diagnose(entry.subject, target, check=entry.check)
            reports += [(entry.subject, report) for report in found]
        return reports
