"""Division, the paper's fourth operation.

Long division, the multiples of b built by additions to the right and labelled in a column. Its
three parts, each in its own file here:
- `layout.yaml`: where b ) a, the quotient, the work area, the multiples and the addition go;
- `procedure.py`: how the teacher divides, one semantic step at a time, composing addition and
  subtraction;
- `templates.yaml`: the teacher's wording (addition's).

Everything else (problems, the answer reader, the score, criteria and agreement) comes from
`ArithmeticTask`.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ssap_arithmetic.teachers import run_procedure

from ..task import ArithmeticTask
from .procedure import division

HERE = Path(__file__).parent


class Division(ArithmeticTask):
    """a / b: the quotient digit by digit, each digit the last multiple of b that fits."""

    operation = "/"
    name = "division"
    version = 1
    layout = HERE / "layout.yaml"
    templates = HERE / "templates.yaml"
    procedure = staticmethod(division)

    def families(self, inputs: Mapping[str, Any]) -> tuple[str, ...]:
        """The problem's structural families, from the procedure's "digit" events: the
        quotient's digits, and whether the last leaves no remainder, in the order of
        families.FAMILIES."""
        tree = run_procedure(self.procedure, self.lay_out(inputs))
        digits = [d for step in tree.steps for name, d in step.events if name == "digit"]
        q = "".join(str(d["value"]) for d in digits).lstrip("0")  # without leading zeros
        if not q:
            return ("zero-quotient",)
        found = []
        if "0" in q.rstrip("0"):
            found.append("internal-quotient-zero")
        if q.endswith("0"):
            found.append("trailing-quotient-zero")
        if digits[-1]["exact"]:
            found.append("positive-quotient-zero-remainder")
        return tuple(found)
