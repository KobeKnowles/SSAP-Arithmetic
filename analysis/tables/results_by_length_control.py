"""The paper's table of accuracy by operand length for the control: the mean over runs at L = 6 to
8, on the control's test problems, and at L = 9 to 12, on the second holdout, for each
configuration of the control; a dash for one not tested on the second holdout (main trained
longer). From the control's report/control.json (`at_lengths`) and report/second-holdout.json
(`accuracy`).
"""

from analysis.common import CONTROL_CELLS, operation, report, write_table

LABEL = "results-by-length-control"
CELLS = ("main", "9x9 view at 1e-4", "main trained longer", "5x5 view at 1e-4", "5x5 view at 3e-4")
TESTED = (6, 7, 8)  # the control's test problems
HOLDOUT = (9, 10, 11, 12)  # the second holdout
HEADER = ["Operation", "Field of view, learning rate", *(f"L = {n}" for n in TESTED + HOLDOUT)]


def main() -> None:
    at_lengths = report("control", "control.json")["at_lengths"]
    holdout = report("control", "second-holdout.json")["accuracy"]
    rows = []
    for name, by_cell in at_lengths.items():
        for cell in CELLS:
            tested = [by_cell[cell][str(length)]["mean"] for length in TESTED]
            held = holdout.get(cell, {}).get(name)
            later = (
                ["-"] * len(HOLDOUT) if held is None else [held[str(n)]["mean"] for n in HOLDOUT]
            )
            rows.append([operation(name), CONTROL_CELLS[cell], *tested, *later])
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
