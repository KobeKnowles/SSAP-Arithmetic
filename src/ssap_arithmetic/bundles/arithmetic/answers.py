"""Reading answers, and scoring them exactly.

**Reading an answer field.** Each answer field is parsed as a non-negative decimal integer:
leading zeros are accepted, and a field that is empty or contains a non-digit character is
malformed. Correct answers written with leading zeros are counted and reported.
- A field arrives as bytes, its cells in reading order, EMPTY (128) for an empty cell.
- Empty cells at either end are dropped. What is left must be one or more ASCII digits. So an
  empty cell inside the number, a space or a letter makes the field malformed.
- `read_field` also says whether the number is canonical (no leading zeros), for the count that
  testing reports. The workspace passes the score only the value; `canonical` gives testing the
  flag for a whole answer (evaluate/measurements.py's `non_canonical`): canonical when every
  field is, so a division answer needs both quotient and remainder free of leading zeros.

| Field (· empty) | Read |
| --- | --- |
| ··82 | 82, canonical |
| ·082 | 82, not canonical |
| ···0 | 0, canonical |
| ····, 8·2·, 8␣2·, ·8x2 | malformed |

**Scoring.** The score is 1 exactly when the answer read at Submit equals the reference, the
exact result computed from the problem's own operands, so edited operand cells never change it.
It never goes through the teacher's checkpoints, so any valid method that writes the right answer
scores 1. Division's two fields, quotient and remainder, must both be right. The score is the
shared base's `exact_score`, which `score` here is.
"""

from collections.abc import Mapping

from ssap_arithmetic.environments import EMPTY

from ..base import exact_score as score

__all__ = ["canonical", "read_answer", "read_field", "score"]

DIGITS = frozenset(b"0123456789")


def read_field(cells: bytes) -> tuple[int, bool] | None:
    """The field's value and whether it is canonical, or None if it is malformed."""
    written = cells.strip(bytes([EMPTY]))  # empty cells at either end
    if not written or any(symbol not in DIGITS for symbol in written):
        return None
    text = written.decode("ascii")
    return int(text), text == str(int(text))


def read_answer(fields: Mapping[str, bytes]) -> int | tuple[int, ...] | None:
    """The answer the answer fields hold, in the layout's order: one field's value, or a tuple of
    values (division: quotient, remainder). None if any field is malformed."""
    readings = [read_field(cells) for cells in fields.values()]
    values = []
    for reading in readings:
        if reading is None:
            return None
        values.append(reading[0])
    return values[0] if len(values) == 1 else tuple(values)


def canonical(fields: Mapping[str, bytes]) -> bool:
    """Whether the written answer is canonical: every field well formed, with no leading zero.
    `0` itself is canonical; `082` isn't. A malformed field isn't canonical."""
    readings = [read_field(cells) for cells in fields.values()]
    return all(reading is not None and reading[1] for reading in readings)
