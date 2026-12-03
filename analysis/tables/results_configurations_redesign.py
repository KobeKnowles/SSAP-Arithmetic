"""The paper's table of the redesign's results for every configuration, by configuration and
operation: the runs, mean in-range and longer-length accuracy with their 95 % t-intervals, the
runs whose in-range accuracy reaches 0.99, and the scope, the largest L that the accuracy claim
covers. Each variation's results are on the redesign's test sets (the redesign's
report/redesign.json). The main configuration's runs, in-range accuracy, runs reaching 0.99 and
scope are the baseline's (report/results-main.json), and its longer-length accuracy is its
baseline agents' on the redesign's test problems (redesign.json, `main_redesign`).
"""

from analysis.common import CONFIGURATIONS, estimate, operation, report, write_table

LABEL = "results-configurations-redesign"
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
    redesign = report("redesign", "redesign.json")
    rows = []
    for entry in report("baseline", "results-main.json"):
        later = redesign["main_redesign"].get(entry["level"])
        if later is None:
            continue  # the redesign's operations only
        stated = entry["statement"]
        reached = stated["reaching"]["in-range"]
        rows.append(
            [
                CONFIGURATIONS["main"],
                operation(entry["level"]),
                stated["n"],
                *estimate(stated["accuracy"]["in-range"]),
                *estimate(later["accuracy"]),
                f"{reached['count']} of {reached['n']}",
                stated["scope"],
            ]
        )
    for entry in redesign["configurations"]:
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
    order = list(CONFIGURATIONS.values())
    rows.sort(key=lambda row: order.index(row[0]))  # the paper's order; stable within each
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
