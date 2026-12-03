"""What evaluate needs from a task.

A structural protocol: a bundle meets it without importing it. Besides the workspace's contract
and SSAPling's `score`, a task assessed here gives teacher agreement and says whether a written
answer is in canonical form. Arithmetic meets it (bundles/arithmetic/task.py).
"""

from collections.abc import Mapping
from typing import Any, Protocol

from ssapling.data import Record
from ssapling.tasks import Instance, Score

from ssap_arithmetic.environments import WorkspaceTask


class AssessedTask(WorkspaceTask, Protocol):
    """A workspace task that SSAPling scores, with agreement and a canonical form."""

    def score(self, instance: Instance, outcome: Mapping[str, Any] | None) -> Score:
        """The score of the workspace's end report: 1 when the answer is the reference."""
        ...

    def agreement(self, inputs: Mapping[str, Any], record: Record) -> tuple[int, int]:
        """Teacher agreement for one episode, as (m, n): checkpoints matched over its worlds,
        and checkpoints in all, by the paper's rule."""
        ...

    def canonical(self, fields: Mapping[str, bytes]) -> bool:
        """Whether the written answer is in canonical form. `fields` are the answer fields as
        the workspace reads them at Submit: each field's cells in reading order, empty cells
        included."""
        ...
