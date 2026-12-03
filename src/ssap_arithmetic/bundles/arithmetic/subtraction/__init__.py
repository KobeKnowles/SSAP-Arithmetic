"""Subtraction, the paper's second operation.

Designed from the standard written method and addition's conventions. Its three parts, each in
its own file here:
- `layout.yaml`: where the operands, the borrows and the answer go;
- `procedure.py`: how the teacher subtracts, one semantic step at a time;
- `templates.yaml`: the teacher's wording.

Everything else (problems, the answer reader, the score, criteria and agreement) comes from
`ArithmeticTask`.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ssap_arithmetic.teachers import run_procedure

from ..task import ArithmeticTask
from .procedure import subtraction

HERE = Path(__file__).parent


class Subtraction(ArithmeticTask):
    """a - b, column by column, borrowing as needed."""

    operation = "-"
    name = "subtraction"
    version = 1
    layout = HERE / "layout.yaml"
    templates = HERE / "templates.yaml"
    procedure = staticmethod(subtraction)

    def borrows(self, inputs: Mapping[str, Any]) -> list[int]:
        """Each borrow, ones column first, as the zeros it crossed to reach the digit it took
        from (0: the next column's), from the procedure's "borrow" events."""
        tree = run_procedure(self.procedure, self.lay_out(inputs))
        return [
            details["zeros"]
            for step in tree.steps
            for name, details in step.events
            if name == "borrow"
        ]

    def families(self, inputs: Mapping[str, Any]) -> tuple[str, ...]:
        """The problem's structural families, from the procedure's "borrow" events: borrowing
        without crossing zero (every borrow from the next column), or through zero (some borrow
        crossing one), in the order of families.FAMILIES."""
        crossed = self.borrows(inputs)
        found = []
        if crossed and all(zeros == 0 for zeros in crossed):
            found.append("borrowing-without-crossing-zero")
        if any(zeros > 0 for zeros in crossed):
            found.append("borrowing-through-zero")
        return tuple(found)
