"""The paper's table of the baseline's results for every configuration, by configuration and
operation: the runs, mean in-range and longer-length accuracy with their 95 % t-intervals, the
runs whose in-range accuracy reaches 0.99, and the scope (the caption's L ≤ 5). From the
baseline's report/configurations.json.
"""

from analysis.common import CONFIGURATIONS, estimate, operation, report, write_table

LABEL = "results-configurations"
HEADER = [
    "Configuration",
    "Operation",
    "Runs",
    "In-range",
    "In-range low",
    "In-range high",
    "Longer-length",
    "Longer-length low",
    "Longer-length high",
    "Runs reaching 0.99",
    "Scope",
]


def main() -> None:
    rows = []
    for entry in report("baseline", "configurations.json"):
        stated = entry["statement"]
        reached = stated["reaching"]["in-range"]
        rows.append(
            [
                CONFIGURATIONS[entry["configuration"]],
                operation(entry["level"]),
                stated["n"],
                *estimate(stated["accuracy"]["in-range"]),
                *estimate(stated["accuracy"]["longer-length"]),
                f"{reached['count']} of {reached['n']}",
                stated["scope"],
            ]
        )
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
