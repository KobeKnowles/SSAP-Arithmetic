"""The shared task base.

`ProceduralTask` is what every procedural bundle is: one class meeting three contracts at once.
- **SSAPling's task:** `score`, `check_partial`, `generate` and `teaching_resources`.
- **The workspace's** (`environments.WorkspaceTask`): `lay_out`, `read_answer`, `is_correct` and
  `size`.
- **The teacher's** (`teachers.TeachingTask`): `procedure` and `templates`.

A bundle names its parts and plugs in five methods; the base gives everything else:

    class CopyWord(ProceduralTask):
        name = "copy-word"
        version = 1
        layout = HERE / "copy_word.layout.yaml"
        templates = HERE / "templates.yaml"
        procedure = staticmethod(copy_word)

        def instance(self, inputs): ...        # the problem, made from its inputs
        def generate(self, *, params, seed): ...
        def solve(self, inputs): ...           # the exact answer
        def read_answer(self, fields): ...     # the answer fields' bytes -> an answer, or None
        def size(self, inputs): ...            # for a per-size step limit

The five are abstract, so a bundle missing one can't be made, and the error names it.

**Correct and scored:** an answer is correct exactly when it equals
`solve(inputs)`. The score is exact: 1 when the answer read at the end equals the instance's
reference, else 0 with the reason; an episode that never ended has no score, rather than a guessed
0. It never goes through the criteria, so any valid method that writes the right answer scores 1.
A stored record keeps a tuple answer as a list (JSON), so both read a list as a tuple.

**Criteria and agreement** come from the bundle's own procedure (tasks/criteria.py): its
checkpoints, in order. `named_criteria` names and tags each one.

**Skills and prerequisites** are tags a bundle may declare; both are empty unless it does.
"""

import abc
import functools
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

from ssapling.core import load_config
from ssapling.data import Record
from ssapling.tasks import Instance, PartialReport, Score

from ssap_arithmetic.environments import Layout, worlds
from ssap_arithmetic.tasks import lay_out
from ssap_arithmetic.tasks.criteria import (
    Criterion,
    NamedCriterion,
    World,
    agreement,
    criteria_from,
    named_criteria_from,
    staged,
)
from ssap_arithmetic.tasks.layouts import examples as layout_examples
from ssap_arithmetic.teachers import run_procedure


def exact_score(instance: Instance, outcome: Mapping[str, Any] | None) -> Score:
    """The exact score of an episode's outcome: the workspace's end report (its outcome and the
    answer read at the end), or None if the episode never ended.

    1 if the answer equals the instance's reference, else 0; the detail's `result` says correct,
    wrong, malformed or out of budget. An episode that never ended (it failed) has no score,
    rather than a guessed 0.
    """
    if outcome is None:
        return Score.unavailable("the episode didn't end, so there is no answer to score")
    if outcome["outcome"] == "truncated":
        return Score.local(0, {"result": "out of budget"})
    answer = outcome["answer"]
    if answer is None:
        return Score.local(0, {"result": "malformed"})
    if isinstance(answer, list):  # a stored record keeps a tuple answer as a list
        answer = tuple(answer)
    right = answer == instance.reference
    return Score.local(1 if right else 0, {"result": "correct" if right else "wrong"})


class ProceduralTask(abc.ABC):
    """A procedural bundle: its name, version, layout file, template file and procedure, and the
    five methods it plugs in."""

    name: ClassVar[str]
    version: ClassVar[int]
    layout: ClassVar[Path]
    templates: ClassVar[Path]
    procedure: Callable[..., None]
    skills: ClassVar[tuple[str, ...]] = ()
    """The skills the task teaches, as tags; empty unless declared."""
    prerequisites: ClassVar[tuple[str, ...]] = ()
    """The skills it builds on, as tags; empty unless declared."""

    # What a bundle plugs in

    @abc.abstractmethod
    def instance(self, inputs: Mapping[str, Any]) -> Instance:
        """The problem whose inputs are `inputs`, made afresh (for verification)."""

    @abc.abstractmethod
    def generate(self, *, params: Mapping[str, Any] | None = None, seed: int) -> Instance:
        """A problem drawn at `params` from `seed`: the same params and seed give an equal one."""

    @abc.abstractmethod
    def solve(self, inputs: Mapping[str, Any]) -> Any:
        """The exact answer to the problem with `inputs`."""

    @abc.abstractmethod
    def read_answer(self, fields: Mapping[str, bytes]) -> Any:
        """The answer the answer fields hold, or None if it is malformed."""

    @abc.abstractmethod
    def size(self, inputs: Mapping[str, Any]) -> int:
        """The problem's size, for a per-size step limit."""

    # The workspace

    def lay_out(self, inputs: Mapping[str, Any]) -> Layout:
        """The problem on the grid, from the bundle's layout file."""
        return lay_out(self._layout_file, inputs)

    def examples(self) -> list[dict[str, Any]]:
        """The layout file's examples, each its inputs and maybe a note, in file order."""
        return layout_examples(self._layout_file)

    @functools.cached_property
    def _layout_file(self) -> Mapping[str, Any]:
        """The layout file, read once per task: parsing it is most of a layout's cost."""
        layout: Mapping[str, Any] = load_config(self.layout)
        return layout

    def is_correct(self, inputs: Mapping[str, Any], answer: Any) -> bool:
        """Whether `answer` is the problem's exact answer, `solve(inputs)`."""
        if isinstance(answer, list):  # a stored record keeps a tuple answer as a list
            answer = tuple(answer)
        return bool(answer == self.solve(inputs))

    # Scoring, criteria and agreement

    def score(self, instance: Instance, outcome: Mapping[str, Any] | None) -> Score:
        """The exact score of the workspace's end report (`exact_score`)."""
        return exact_score(instance, outcome)

    def criteria(self, inputs: Mapping[str, Any]) -> list[Criterion]:
        """The problem's criteria for teacher agreement: its procedure's checkpoints, in order."""
        return criteria_from(run_procedure(self.procedure, self.lay_out(inputs)))

    def named_criteria(self, inputs: Mapping[str, Any]) -> list[NamedCriterion]:
        """The criteria, each with its name and tags, in order (tasks/criteria.py)."""
        return named_criteria_from(run_procedure(self.procedure, self.lay_out(inputs)))

    def check_partial(self, instance: Instance, state: World) -> PartialReport:
        """How far one workspace state, {(x, y): symbol}, matches the criteria: the share
        matched, and the index of the first unmatched checkpoint (None if all match)."""
        criteria = self.criteria(instance.inputs)
        matched = staged(criteria, state)
        return PartialReport(
            progress=matched / len(criteria) if criteria else 1.0,
            first_error=matched if matched < len(criteria) else None,
        )

    def agreement(self, inputs: Mapping[str, Any], record: Record) -> tuple[int, int]:
        """Teacher agreement for one episode, as (m, n): checkpoints matched over its worlds,
        and checkpoints in all. The record must be live or full."""
        criteria = self.criteria(inputs)
        seen = [{(x, y): symbol for x, y, symbol in world.cells()} for world in worlds(record)]
        return agreement(criteria, seen), len(criteria)

    def teaching_resources(self) -> dict[str, Any]:
        """What a teacher of this task may use: the procedure, the templates and the layout."""
        return {"procedure": self.procedure, "templates": self.templates, "layout": self.layout}
