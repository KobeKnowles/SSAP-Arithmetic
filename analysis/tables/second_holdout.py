"""The paper's table of accuracy on the second holdout: for each configuration tested there, the
mean over runs at each operand length L = 9 to 12 with its 95 % t-interval, and whether the value
is the same in every run (the paper then gives no interval). From the control's
report/second-holdout.json (`accuracy`).
"""

from analysis.common import CONTROL_CELLS, estimate, operation, report, write_table

LABEL = "second-holdout"
CELLS = ("main", "5x5 view at 1e-4", "5x5 view at 3e-4", "9x9 view at 1e-4")
LENGTHS = (9, 10, 11, 12)
HEADER = [
    "Operation",
    "Field of view, learning rate",
    *(f"L = {n}{end}" for n in LENGTHS for end in ("", " low", " high", " same in every run")),
]


def main() -> None:
    accuracy = report("control", "second-holdout.json")["accuracy"]
    rows = []
    for name in accuracy["main"]:
        for cell in CELLS:
            cells = []
            for n in LENGTHS:
                found = accuracy[cell][name][str(n)]
                cells += [*estimate(found), "yes" if found["sd"] == 0 else "no"]
            rows.append([operation(name), CONTROL_CELLS[cell], *cells])
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
