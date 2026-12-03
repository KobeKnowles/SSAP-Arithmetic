"""The arithmetic task.

`ArithmeticTask` is what each operation's bundle is: a `ProceduralTask` (bundles/base.py), which
gives the layout, the exact score, the criteria for teacher agreement, which are the procedure's
checkpoints, partial checks, agreement and teaching resources. Arithmetic plugs in its problems
(problems.py), its solver (the reference), the answer reader (answers.py) and its size, and adds
the collections' samplers, constraints and enumeration (sampling.py: data's `SamplingTask`).

A bundle is a subclass naming its operation, layout file, template file and procedure:

    class Addition(ArithmeticTask):
        operation = "+"
        name = "addition"
        version = 1
        layout = HERE / "layout.yaml"
        templates = HERE / "templates.yaml"
        procedure = staticmethod(addition)
"""

from collections.abc import Iterator, Mapping
from typing import Any, ClassVar

from ssapling.data import Sampler
from ssapling.tasks import Instance

from ..base import ProceduralTask
from . import answers, problems, sampling


class ArithmeticTask(ProceduralTask):
    """An arithmetic bundle: its operation, layout file, template file and procedure."""

    operation: ClassVar[str]

    # Problems

    def problem(self, a: int, b: int) -> Instance:
        """The problem `a operation b` (problems.problem)."""
        return problems.problem(self.operation, a, b)

    def generate(self, *, params: Mapping[str, Any] | None = None, seed: int) -> Instance:
        """A problem drawn uniformly at the length pair `params["lengths"]`, from `seed`; with
        `params["digits"]`, each digit drawn from that string (problems.generate).

        Raises:
            ValueError: No length pair is given, or none has a valid problem.
        """
        if not params or "lengths" not in params:
            raise ValueError('generating a problem needs params={"lengths": [len_a, len_b]}')
        lengths = params["lengths"]
        return problems.generate(
            self.operation, (lengths[0], lengths[1]), seed, params.get("digits")
        )

    def instance(self, inputs: Mapping[str, Any]) -> Instance:
        """The problem whose inputs are `inputs`, made afresh (for verification)."""
        return self.problem(inputs["a"], inputs["b"])

    def solve(self, inputs: Mapping[str, Any]) -> int | tuple[int, int]:
        """The exact result of the problem's own operands (problems.reference)."""
        return problems.reference(self.operation, inputs["a"], inputs["b"])

    # Collections

    def sampler(self, name: str, settings: Mapping[str, Any]) -> Sampler:
        """The sampler `name` at the length pair in `settings` (sampling.py)."""
        return sampling.sampler(self, name, settings)

    def possible(self, name: str, settings: Mapping[str, Any], params: Mapping[str, Any]) -> bool:
        """Whether the sampler `name` can draw anything at `params`, by constraints alone."""
        return sampling.possible(self.operation, name, settings, params)

    def every_problem(self, params: Mapping[str, Any]) -> Iterator[Instance]:
        """Every valid problem at the length pair in `params`, with its families."""
        return sampling.every_problem(self.operation, params)

    # The workspace

    def read_answer(self, fields: Mapping[str, bytes]) -> int | tuple[int, ...] | None:
        """The answer the answer fields hold (answers.read_answer)."""
        return answers.read_answer(fields)

    def canonical(self, fields: Mapping[str, bytes]) -> bool:
        """Whether the written answer has no leading zero in any field (answers.canonical), for
        testing's `non_canonical` (evaluate/measurements.py)."""
        return answers.canonical(fields)

    def size(self, inputs: Mapping[str, Any]) -> int:
        """L, the longer operand's length: for a per-size step limit, which the teacher pass and
        the teacher checks use (testing's step limit is 1.5 T_teach)."""
        return max(problems.length(inputs["a"]), problems.length(inputs["b"]))
