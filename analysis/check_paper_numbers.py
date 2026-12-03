"""Every number the paper prints, compared with the tables rebuilt from the records.

    python -m analysis.check_paper_numbers

analysis/paper-numbers.csv lists the paper's printed values, one a row: the table (a label of
results/tables/, or `prose` for the numbers in the text), the row (its key columns' values,
joined by " / "), the column, the value as printed, its format, and a note. Each value is read
from its table's cell and shown as the paper shows it, then compared with the printed text:

- a Python format, such as `.3f`, `+.3f`, `.2f`, `,d` or `.0%`, as Python's f-strings round the
  stored float (a value half-way at the last digit follows its binary form, as the paper does);
  a zero is written without its sign, so -0.000 reads as 0.000;
- `e`: a learning rate, 0.0003 as 3e-4;
- `text`: the cell's text as it is (verdicts, dashes, counts written "6 of 10");
- `over` and `under`: the value lies above or below the printed bound ("over sixty times");
- `not checked`: listed and counted, never compared; the note says why.

It prints each table's count of values checked, matched and not checked, then every mismatch
with both values, and exits with 1 if there is any.
"""

import csv
import sys
from collections.abc import Mapping
from pathlib import Path

from analysis.common import TABLES, utf8_output

NUMBERS = Path("analysis/paper-numbers.csv")
NOT_CHECKED = "not checked"


def shown(value: str, form: str) -> str:
    """A table's value as the paper shows it in format `form` (module docstring)."""
    if form == "text":
        return value
    number: float = int(value) if value.lstrip("-").isdigit() else float(value)
    if form == "e":
        mantissa, exponent = f"{number:.0e}".split("e")
        return f"{mantissa}e{int(exponent)}"
    text = format(number, form)
    if text.lstrip("+-").strip("0.,%") == "":
        text = text.lstrip("+-")  # a zero has no sign
    return text


def agrees(value: str, printed: str, form: str) -> bool:
    """Whether a table's value agrees with the printed one in format `form`."""
    if form == "over":
        return float(value) > float(printed)
    if form == "under":
        return float(value) < float(printed)
    return shown(value, form) == printed


def _rows(label: str, cache: dict[str, list[dict[str, str]]]) -> list[dict[str, str]]:
    """results/tables/<label>.csv, read once."""
    if label not in cache:
        with (TABLES / f"{label}.csv").open(encoding="utf-8", newline="") as handle:
            cache[label] = list(csv.DictReader(handle))
    return cache[label]


def cell(number: Mapping[str, str], cache: dict[str, list[dict[str, str]]]) -> str:
    """The table cell a printed value names.

    Raises:
        LookupError: The table has no such row (or more than one) or no such column.
    """
    rows = _rows(number["table"], cache)
    keys = number["row"].split(" / ")
    found = [row for row in rows if list(row.values())[: len(keys)] == keys]
    if len(found) != 1:
        raise LookupError(f"{len(found)} rows {number['row']!r}")
    if number["column"] not in found[0]:
        raise LookupError(f"no column {number['column']!r}")
    return found[0][number["column"]]


def main() -> int:
    utf8_output()
    with NUMBERS.open(encoding="utf-8", newline="") as handle:
        numbers = list(csv.DictReader(handle))
    cache: dict[str, list[dict[str, str]]] = {}
    counts: dict[str, list[int]] = {}  # checked, matched, not checked
    mismatches = []
    for number in numbers:
        held = counts.setdefault(number["table"], [0, 0, 0])
        if number["format"] == NOT_CHECKED:
            held[2] += 1
            continue
        held[0] += 1
        where = f"{number['table']}: {number['row']}: {number['column']}"
        try:
            value = cell(number, cache)
        except (OSError, LookupError) as error:
            mismatches.append(f"{where}: printed {number['printed']}, {error}")
            continue
        if agrees(value, number["printed"], number["format"]):
            held[1] += 1
        else:
            got = value if number["format"] in ("over", "under") else shown(value, number["format"])
            mismatches.append(
                f"{where}: printed {number['printed']}, table {got} ({value}, {number['format']})"
            )
    width = max(len(label) for label in counts)
    print(f"{'table':{width}}  checked  matched  not checked")
    for label, (checked, matched, skipped) in counts.items():
        print(f"{label:{width}}  {checked:7d}  {matched:7d}  {skipped:11d}")
    totals = [sum(held[i] for held in counts.values()) for i in range(3)]
    print(f"{'total':{width}}  {totals[0]:7d}  {totals[1]:7d}  {totals[2]:11d}")
    for line in mismatches:
        print(f"MISMATCH {line}")
    unchecked = [n for n in numbers if n["format"] == NOT_CHECKED]
    for number in unchecked:
        print(
            f"not checked: {number['table']}: {number['row']}: {number['column']}: {number['note']}"
        )
    print(f"{len(mismatches)} mismatches")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
