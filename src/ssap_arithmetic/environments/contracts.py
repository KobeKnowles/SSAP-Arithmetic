"""What the workspace needs from a task bundle.

A structural protocol: a bundle meets it without importing it. The arithmetic bundles are
SSAPling tasks that also meet it.
"""

from collections.abc import Mapping
from typing import Any, Protocol

from .types import Layout


class WorkspaceTask(Protocol):
    """Lays out a problem, reads its answer and judges it.

    The workspace sees only the instance's inputs, never its reference, and never scores: the
    task's SSAPling `score` judges the outcome the workspace reports.

    **A goal judged on the whole state.** A task may also have

        def read_state(self, state: State) -> Any:
            '''The reading of the whole state (environments.State), or None if malformed.'''

    and is then judged on the state: its reading takes the answer's place everywhere, in
    `is_correct`, the end report and the score, and `read_answer` is never called. A Protocol
    can't make a method optional, so the workspace looks for `read_state` by name.
    """

    @property
    def name(self) -> str:
        """The task's name, recorded with every episode."""
        ...

    @property
    def version(self) -> int:
        """The task's version, recorded with every episode."""
        ...

    def lay_out(self, inputs: Any) -> Layout:
        """The cells and fields of the problem given by `inputs`."""
        ...

    def read_answer(self, fields: Mapping[str, bytes]) -> Any:
        """The answer the answer fields hold, or None if it is malformed.

        Each field's contents arrive as bytes, in reading order, empty cells included.
        """
        ...

    def is_correct(self, inputs: Any, answer: Any) -> bool:
        """Whether `answer` is right for the problem given by `inputs`."""
        ...

    def size(self, inputs: Any) -> int:
        """The problem's size, for a per_size step limit."""
        ...
