"""Multiplication, the paper's third operation.

Its three parts, each in its own file here:
- `layout.yaml`: where the operands, the marks, the answer and the addition's rows go;
- `procedure.py`: how the teacher multiplies, one semantic step at a time, composing addition;
- `templates.yaml`: the teacher's wording (addition's).

Everything else (problems, the answer reader, the score, criteria and agreement) comes from
`ArithmeticTask`.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ssap_arithmetic.teachers import run_procedure

from ..task import ArithmeticTask
from .procedure import multiplication

HERE = Path(__file__).parent


class Multiplication(ArithmeticTask):
    """a * b, one digit of b at a time, each partial product added to a running total."""

    operation = "*"
    name = "multiplication"
    version = 1
    layout = HERE / "layout.yaml"
    templates = HERE / "templates.yaml"
    procedure = staticmethod(multiplication)

    def families(self, inputs: Mapping[str, Any]) -> tuple[str, ...]:
        """The problem's structural families, from the procedure's "carry" events: a carry
        recorded while forming a partial product, or one recorded by the addition that adds it to
        the running total (a step called through `add`), in the order of families.FAMILIES."""
        tree = run_procedure(self.procedure, self.lay_out(inputs))
        forming = adding = False
        for step in tree.steps:
            if any(name == "carry" for name, _ in step.events):
                if any(call.name == "add" for call in step.calls):
                    adding = True
                else:
                    forming = True
        found = []
        if forming:
            found.append("partial-product-carry")
        if adding:
            found.append("running-total-carry")
        return tuple(found)
