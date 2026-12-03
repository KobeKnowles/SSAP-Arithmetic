"""The paper's table of structural families within the formation range: for the main
configuration on the in-range test set, each family's accuracy on its targeted problems, accuracy
on the uniform-sample problems outside the family at the same length pairs, their difference with
its 95 % t-interval over runs, and whether the family holds (the interval lies above -δ). From
the baseline's report/families-in-range.json, its rows on the in-range test set (it holds the
longer-length test set's too).
"""

from analysis.common import FAMILIES, operation, report, write_table

LABEL = "families-in-range"
HEADER = [
    "Operation",
    "Family",
    "Family accuracy",
    "Uniform-sample accuracy",
    "Difference",
    "Difference low",
    "Difference high",
    "Holds",
]


def main() -> None:
    rows = []
    for entry in report("baseline", "families-in-range.json"):
        if entry["collection"] != "in-range":
            continue
        rows.append(
            [
                operation(entry["level"]),
                FAMILIES[entry["split"]],
                entry["measure"],
                entry["reference"],
                entry["estimate"],
                entry["low"],
                entry["high"],
                "Yes" if entry["holds"] else "No",
            ]
        )
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
