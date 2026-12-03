"""What the table scripts share: where they read and write, the paper's names, and the format of
results/tables/.

Every script runs from the repository's root. It reads the analysis outputs in
outputs/analysis/<round>/ (`build_records` rebuilds them) and the shipped records in records/,
and writes one CSV file in results/tables/: a row for each row of the paper's table, its key
columns first. Values are written at full precision, a float as Python writes it (it reads back
exactly); `check_paper_numbers` rounds them as the paper prints them.
"""

import csv
import io
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

OUTPUTS = Path("outputs/analysis")  # the analysis outputs, by round
RECORDS = Path("records")  # the shipped records
DATA = Path("data")  # the sets
RESULTS = Path("results")
TABLES = RESULTS / "tables"

OPERATIONS = ("addition", "subtraction", "multiplication", "division")
CONFIGURATIONS = {  # each configuration's name in the records, and in the paper, in its order
    "main": "Main",
    "D1": "Staged curriculum",
    "U0": "No utterances",
    "5x5 view": "5x5 view",
    "13x13 view": "13x13 view",
    "64 latents": "64 latents",
    "burn-in": "Burn-in",
    "whole episodes": "Whole episodes",
}
FAMILIES = {  # each structural family's name in the records, and in the paper
    "isolated-carry": "Isolated carry",
    "full-length-carry": "Full-length carry",
    "borrowing-without-crossing-zero": "Borrowing without crossing zero",
    "borrowing-through-zero": "Borrowing through zero",
    "partial-product-carry": "Partial-product carry",
    "running-total-carry": "Running-total carry",
    "zero-quotient": "Zero quotient",
    "internal-quotient-zero": "Internal quotient zero",
    "trailing-quotient-zero": "Trailing quotient zero",
    "positive-quotient-zero-remainder": "Positive quotient, zero remainder",
}
CONTROL_CELLS = {  # the control's cells, and their field of view and learning rate in the paper
    "main": "9x9, 3e-4 (main)",
    "9x9 view at 1e-4": "9x9, 1e-4",
    "main trained longer": "9x9, main trained longer",
    "5x5 view at 1e-4": "5x5, 1e-4",
    "5x5 view at 3e-4": "5x5, 3e-4",
}
TEST_SETS = {  # a figure's regions: the set each length's values come from
    "in-range": "in-range test set",
    "longer-length": "longer-length test set",
    "holdout": "first holdout",
}


def operation(name: str) -> str:
    """An operation's name as the paper's tables write it."""
    return name.capitalize()


def times(text: str) -> str:
    """`text` with each field of view written as the paper writes it, a multiplication sign in
    place of the x of 5x5."""
    return re.sub(r"(\d)x(\d)", "\\1\u00d7\\2", text)


def load(path: Path) -> Any:
    """A JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def report(round_: str, name: str) -> Any:
    """A report the analysis wrote: outputs/analysis/<round>/report/<name>."""
    return load(OUTPUTS / round_ / "report" / name)


def figure(round_: str, name: str) -> Any:
    """A figure's data: outputs/analysis/<round>/figures/<name>.json."""
    return load(OUTPUTS / round_ / "figures" / f"{name}.json")


def estimate(found: Mapping[str, Any]) -> list[Any]:
    """A summary's mean and the ends of its interval."""
    return [found["mean"], found["low"], found["high"]]


def same(a: float, b: float) -> str:
    """Whether two values are equal, up to the rounding of a sum's order: yes or no."""
    return "yes" if abs(a - b) < 1e-12 else "no"


def _cell(value: Any) -> Any:
    """A value as the table holds it: text with fields of view as the paper writes them, an
    empty cell for None, a number as it is."""
    if value is None:
        return ""
    return times(value) if isinstance(value, str) else value


def write_table(label: str, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> Path:
    """Write results/tables/<label>.csv: the header, then the rows (`_cell`)."""
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / f"{label}.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow([_cell(name) for name in header])
        writer.writerows([_cell(value) for value in row] for row in rows)
    print(f"wrote {path.as_posix()}")
    return path


def read_table(label: str) -> list[dict[str, str]]:
    """results/tables/<label>.csv, a dict for each row."""
    with (TABLES / f"{label}.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def utf8_output() -> None:
    """Print in UTF-8 whatever the platform's default (Windows writes redirected output in its
    locale's code page): the tables' names hold δ and the multiplication sign."""
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
