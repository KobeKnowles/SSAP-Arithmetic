"""Addition, the paper's first operation.

Its three parts, each in its own file here:
- `layout.yaml`: where the operands, the answer and any working go;
- `procedure.py`: how the teacher adds, one semantic step at a time;
- `templates.yaml`: the teacher's wording.

Everything else (problems, the answer reader, the score, criteria and agreement) comes from
`ArithmeticTask`.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ssap_arithmetic.teachers import run_procedure

from ..task import ArithmeticTask
from .procedure import addition

HERE = Path(__file__).parent


class Addition(ArithmeticTask):
    """a + b, column by column."""

    operation = "+"
    name = "addition"
    version = 1
    layout = HERE / "layout.yaml"
    templates = HERE / "templates.yaml"
    procedure = staticmethod(addition)

    def carry_chain_length(self, inputs: Mapping[str, Any]) -> int:
        """The most consecutive operand columns that carry, from the procedure's "carry" events;
        0 if none does."""
        columns = self._carries(inputs)
        longest = run = 0
        for column in range(max(columns, default=-1) + 1):
            run = run + 1 if column in columns else 0
            longest = max(longest, run)
        return longest

    def families(self, inputs: Mapping[str, Any]) -> tuple[str, ...]:
        """The problem's structural families, from the procedure's "carry" events: an
        isolated carry (a chain of one), or a full-length one (every operand column, two or
        more), in the order of families.FAMILIES."""
        chain = self.carry_chain_length(inputs)
        width = max(len(str(inputs["a"])), len(str(inputs["b"])))
        if chain == 1:
            return ("isolated-carry",)
        if chain == width >= 2:
            return ("full-length-carry",)
        return ()

    def _carries(self, inputs: Mapping[str, Any]) -> set[int]:
        """The operand columns whose sum carries, as the procedure records them."""
        tree = run_procedure(self.procedure, self.lay_out(inputs))
        return {
            details["column"]
            for step in tree.steps
            for name, details in step.events
            if name == "carry"
        }
