"""The data of the paper's figure of accuracy against operand length by configuration
(results/figures/results-length-by-variation.pdf): the baseline's multiplication and division,
then the redesign's addition and subtraction, a row for each configuration and length L: the set
the values come from, the runs, the mean over runs with its 95 % interval, and whether that mean
is the one the reports give. In the redesign, the main configuration's means are the baseline's
up to L = 5 and from L = 9, and its baseline agents' on the redesign's test problems at L = 6 to 8.
From the redesign's figures/results-length-by-variation.json and the reports: the baseline's
configurations.json and results-main.json, and the redesign's redesign.json.
"""

from collections.abc import Mapping
from typing import Any

from analysis.common import CONFIGURATIONS, TEST_SETS, figure, operation, report, same, write_table

LABEL = "results-length-by-variation"
HEADER = [
    "Round",
    "Operation",
    "Configuration",
    "L",
    "Test set",
    "Runs",
    "Mean",
    "Low",
    "High",
    "Mean as reported",
]
REPORTED = {"in-range": "in-range", "longer-length": "longer-length", "holdout": "holdout-1"}

Key = tuple[str, str, str, str, int]  # round, operation, configuration, region, L


def _reported() -> dict[Key, float]:
    """Each line's means as the reports give them."""
    found: dict[Key, float] = {}

    def add(round_: str, level: str, name: str, at_lengths: Mapping[str, Any]) -> None:
        for region, collection in REPORTED.items():
            for length, summary in at_lengths.get(collection, {}).items():
                found[round_, level, name, region, int(length)] = summary["mean"]

    for entry in report("baseline", "configurations.json"):
        add("baseline", entry["level"], entry["configuration"], entry["at_lengths"])
    redesign = report("redesign", "redesign.json")
    for entry in redesign["configurations"]:
        add("redesign", entry["level"], entry["configuration"], entry["at_lengths"])
    for entry in report("baseline", "results-main.json"):
        later = redesign["main_redesign"].get(entry["level"])
        if later is not None:  # the main agents on the redesign's test problems at L = 6 to 8
            add(
                "redesign",
                entry["level"],
                "main",
                {**entry["at_lengths"], "longer-length": later["at"]},
            )
    return found


def main() -> None:
    reported = _reported()
    rows = []
    for part in figure("redesign", "results-length-by-variation")["parts"]:
        round_ = part["name"]
        for panel in part["data"]["panels"]:
            for series in panel["series"]:
                for point in series["points"]:
                    rows.append(
                        [
                            round_.capitalize(),
                            operation(panel["title"]),
                            CONFIGURATIONS[series["label"]],
                            point["x"],
                            TEST_SETS[point["region"]],
                            point["n"],
                            point["y"],
                            point["low"],
                            point["high"],
                            same(
                                point["y"],
                                reported[
                                    round_,
                                    panel["title"],
                                    series["label"],
                                    point["region"],
                                    point["x"],
                                ],
                            ),
                        ]
                    )
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
