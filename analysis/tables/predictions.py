"""The paper's table of the predictions about the field of view, on the redesign's longer-length
test problems over 10 runs paired by seed: for each prediction, the variation, operation and
length L, whether the main configuration is predicted to be less (<) or more (>) accurate than
the variation there (or at least as accurate, ≥), each configuration's mean accuracy, their
difference, main configuration less variation, with its 95 % t-interval, and whether the
prediction is borne out. From the redesign's report/redesign.json (`by_length`), which tests
every prediction of records/redesign/predictions.json; the paper's table gives those with a
strict direction.
"""

from collections.abc import Mapping
from typing import Any

from analysis.common import CONFIGURATIONS, operation, report, write_table

LABEL = "predictions"
HEADER = [
    "Variation",
    "Operation",
    "L",
    "Predicted for main",
    "Main",
    "Variation mean",
    "Difference",
    "Difference low",
    "Difference high",
    "Borne out",
]


def predicted(test: Mapping[str, Any]) -> str:
    """The direction predicted for the main configuration against the variation."""
    if test["kind"] == "equal_or_higher":
        return "≥" if test["expected"] == "main" else "≤"
    return ">" if test["expected"] == "main" else "<"


def main() -> None:
    rows = []
    for test in report("redesign", "redesign.json")["by_length"]["tests"]:
        rows.append(
            [
                CONFIGURATIONS[test["configuration"]],
                operation(test["level"]),
                test["split"],
                predicted(test),
                test["means"]["main"],
                test["means"]["variation"],
                test["estimate"],
                test["low"],
                test["high"],
                "yes" if test["holds"] else "no",
            ]
        )
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
