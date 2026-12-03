"""The paper's table of body movement in the teacher's demonstrations of addition and subtraction:
by operation and operand length L, the operand row's width in cells and, under each field of
view, the cells of the opening walk (Walk) and the body moves after it (Later). The redesign's
`moves` command, written as a table (`python -m ssap_arithmetic.study.redesign moves` prints the
same counts, with the arm's and the symbol's offsets): every problem of the baseline's sets and
the shortest problems, and fresh problems at L = 9 to 12 (src/ssap_arithmetic/study/redesign/
teacher_moves.py says how they are drawn). A cell lists each walk found, separated by /, and the
least and greatest later moves.
"""

from collections.abc import Sequence
from pathlib import Path

from analysis.common import DATA, operation, write_table
from ssap_arithmetic.study.redesign.teacher_moves import VIEWS, count

LABEL = "teacher-moves"
SPECIFICATION = DATA / "specifications" / "baseline.yaml"
HEADER = [
    "Operation",
    "L",
    "Row width",
    *(f"{view} {column}" for view in VIEWS for column in ("Walk", "Later")),
]


def _span(pair: Sequence[int]) -> str:
    low, high = pair
    return str(low) if low == high else f"{low} to {high}"


def main() -> None:
    found = count(Path(DATA), SPECIFICATION)
    rows = []
    for name, by_view in found.items():
        for length in sorted({length for by_length in by_view.values() for length in by_length}):
            cells: list[str] = []
            for view in VIEWS:
                entry = by_view[view][length]
                cells += ["/".join(map(str, entry["walks"])), _span(entry["later"])]
            rows.append([operation(name), length, length + 2, *cells])
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
