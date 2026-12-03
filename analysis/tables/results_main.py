"""The paper's table of results of the main configuration, by operation: in-range and
longer-length accuracy with their 95 % t-intervals, the runs whose in-range accuracy reaches 0.99,
teacher agreement on solved in-range problems, and the mean cost of one run in millions of
processed steps and in GPU-hours. From the baseline's report/results-main.json.
"""

from analysis.common import estimate, operation, report, write_table

LABEL = "results-main"
HEADER = [
    "Operation",
    "In-range",
    "In-range low",
    "In-range high",
    "Longer-length",
    "Longer-length low",
    "Longer-length high",
    "Runs reaching 0.99",
    "Teacher agreement",
    "Steps (M)",
    "GPU-h",
]


def main() -> None:
    rows = []
    for entry in report("baseline", "results-main.json"):
        stated = entry["statement"]
        reached = stated["reaching"]["in-range"]
        rows.append([
            operation(entry["level"]),
            *estimate(stated["accuracy"]["in-range"]),
            *estimate(stated["accuracy"]["longer-length"]),
            f"{reached['count']} of {reached['n']}",
            entry["agreement"]["in-range"]["mean"],
            entry["costs"]["processed_steps"]["mean"] / 1e6,
            entry["hours"]["total"] / stated["n"],
        ])  # fmt: skip
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
