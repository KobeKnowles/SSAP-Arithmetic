"""Reports: what a check found, verdict first.

A report holds a verdict (`ok`, `problem`, or `look` when a person must judge), a one-sentence
finding with its number, and evidence that points where to look next: tables and notes. A run
saves each report of its guards as plain data (`saved_report`).
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

Verdict = Literal["ok", "problem", "look"]
VERDICTS: tuple[Verdict, ...] = ("ok", "problem", "look")


@dataclass(frozen=True)
class Table:
    """Evidence laid out in columns."""

    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]


Evidence = Table | str


@dataclass(frozen=True)
class Report:
    """What one check found.

    Attributes:
        verdict: ok, problem, or look: no automatic verdict, so a person judges.
        finding: One sentence, on one line.
        evidence: Tables and notes, pointing where to look next.
        check: The check that made it, filled in by `diagnose`.
    """

    verdict: Verdict
    finding: str
    evidence: tuple[Evidence, ...] = ()
    check: str | None = None

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(f"a verdict is ok, problem or look; got {self.verdict!r}")
        if not self.finding.strip() or "\n" in self.finding:
            raise ValueError(f"a finding is one sentence on one line; got {self.finding!r}")

    @classmethod
    def ok(cls, finding: str, evidence: Iterable[Evidence] = ()) -> "Report":
        """The subject behaves as intended."""
        return cls("ok", finding, tuple(evidence))

    @classmethod
    def problem(cls, finding: str, evidence: Iterable[Evidence] = ()) -> "Report":
        """The subject doesn't behave as intended."""
        return cls("problem", finding, tuple(evidence))

    @classmethod
    def look(cls, finding: str, evidence: Iterable[Evidence] = ()) -> "Report":
        """No automatic verdict: a person judges the evidence."""
        return cls("look", finding, tuple(evidence))


def saved_report(report: Report) -> dict[str, Any]:
    """`report` as it is saved: plain data, with table cells as text. A run's guards save this
    form (train/guards.py)."""
    evidence: list[dict[str, Any]] = []
    for item in report.evidence:
        if isinstance(item, Table):
            rows = [[str(cell) for cell in row] for row in item.rows]
            evidence.append({"table": {"columns": list(item.columns), "rows": rows}})
        else:
            evidence.append({"text": item})
    return {
        "check": report.check,
        "verdict": report.verdict,
        "finding": report.finding,
        "evidence": evidence,
    }
