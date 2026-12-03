"""The data of the paper's figure of accuracy against operand length for the main configuration
(results/figures/results-length.pdf), a row for each operation and length L: the set the values
come from, the runs drawn as thin lines, whether L lies in the shaded formation range, the mean
over runs with its 95 % interval, whether that mean is the one the report gives, and the shares
of problems that failed by kind of failure. From the baseline's figures/results-length.json and
report/results-main.json.
"""

from analysis.common import TEST_SETS, figure, operation, report, same, write_table

LABEL = "results-length"
HEADER = [
    "Operation",
    "L",
    "Test set",
    "Runs shown",
    "Formation range",
    "Mean",
    "Low",
    "High",
    "Mean as reported",
    "No submission",
    "Malformed",
    "Incorrect",
]
REPORTED = {"in-range": "in-range", "longer-length": "longer-length", "holdout": "holdout-1"}


def main() -> None:
    reported = {
        entry["level"]: entry["at_lengths"] for entry in report("baseline", "results-main.json")
    }
    rows = []
    for panel in figure("baseline", "results-length")["panels"]:
        name = panel["title"]
        low, high = panel["shade"]
        runs = [series for series in panel["series"] if series["kind"] == "run"]
        mean = next(series for series in panel["series"] if series["kind"] == "mean")
        failures = {point["x"]: point["parts"] for point in panel["failures"]}
        for point in mean["points"]:
            length = point["x"]
            at = reported[name][REPORTED[point["region"]]][str(length)]["mean"]
            parts = failures[length]
            rows.append(
                [
                    operation(name),
                    length,
                    TEST_SETS[point["region"]],
                    sum(any(p["x"] == length for p in series["points"]) for series in runs),
                    "yes" if low <= length <= high else "no",
                    point["y"],
                    point["low"],
                    point["high"],
                    same(point["y"], at),
                    parts["no submission"],
                    parts["malformed"],
                    parts["incorrect"],
                ]
            )
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
