"""The paper's table of the control's comparisons at operand length L, over 10 runs paired by seed
on the control's test problems: the mean accuracy of the configuration named first and of the one
named second, their difference, first less second, with its 95 % t-interval, and where the
interval lies relative to zero. From the control's report/control.json (`comparisons`).
"""

from collections.abc import Mapping
from typing import Any

from analysis.common import operation, report, write_table

LABEL = "control-comparisons"
HEADER = [
    "Comparison",
    "Operation",
    "L",
    "First",
    "Second",
    "Difference",
    "Difference low",
    "Difference high",
    "Interval",
]


def relative(difference: Mapping[str, Any]) -> str:
    """Where an interval lies relative to zero."""
    if difference["low"] > 0:
        return "Above zero"
    if difference["high"] < 0:
        return "Below zero"
    return "Includes zero"


def main() -> None:
    rows = []
    for name, by_operation in report("control", "control.json")["comparisons"].items():
        pair = name.rsplit(", L = ", 1)[0]
        for level, entry in by_operation.items():
            first, second = entry["direction"].split(" - ")
            difference = entry["difference"]
            rows.append(
                [
                    pair,
                    operation(level),
                    entry["length"],
                    entry["means"][first],
                    entry["means"][second],
                    difference["estimate"],
                    difference["low"],
                    difference["high"],
                    relative(difference),
                ]
            )
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
