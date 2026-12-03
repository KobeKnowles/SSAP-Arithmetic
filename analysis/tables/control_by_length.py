"""The paper's table of accuracy by length on the control's test problems: for each configuration
of the control, the mean over runs at L = 6 to 8 with its 95 % t-interval; with the caption's
in-range accuracy of the control's two new configurations, on their own test problems. From the
control's report/control.json (`at_lengths` and `configurations`).
"""

from analysis.common import CONTROL_CELLS, estimate, operation, report, write_table

LABEL = "control-by-length"
CELLS = ("main", "5x5 view at 1e-4", "5x5 view at 3e-4", "9x9 view at 1e-4", "main trained longer")
LENGTHS = (6, 7, 8)
HEADER = [
    "Operation",
    "Field of view, learning rate",
    *(f"L = {n}{end}" for n in LENGTHS for end in ("", " low", " high")),
    "In-range",
]


def main() -> None:
    made = report("control", "control.json")
    rows = []
    for name, by_cell in made["at_lengths"].items():
        trained = made["configurations"][name]
        for cell in CELLS:
            at = [value for n in LENGTHS for value in estimate(by_cell[cell][str(n)])]
            in_range = None  # given for the control's own two configurations
            if cell in trained:
                in_range = trained[cell]["statement"]["accuracy"]["in-range"]["mean"]
            rows.append([operation(name), CONTROL_CELLS[cell], *at, in_range])
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
