"""What the procedural teacher needs from a task.

A structural protocol: a bundle meets it without importing it, as the arithmetic bundles do.
"""

import os
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from ssap_arithmetic.environments import WorkspaceTask


class TeachingTask(WorkspaceTask, Protocol):
    """A workspace task with its procedure and its utterance templates.

    `procedure(p, **fields)` is written against `p` (teachers/procedure.py) and takes the layout's
    fields by name. `templates` is the bundle's template file, or the templates themselves.
    """

    @property
    def procedure(self) -> Callable[..., None]:
        """The procedure: `procedure(p, **fields)`."""
        ...

    @property
    def templates(self) -> str | os.PathLike[str] | Mapping[str, Any]:
        """The template file, or the templates themselves."""
        ...
