"""Loading a task by name.

`load_task("MODULE:NAME")` imports MODULE from the current directory, as uvicorn does, and makes
NAME with no arguments, through SSAPling's `load_named` (which returns NAME itself, as other areas
use it). A console script doesn't see the current directory otherwise.
"""

from typing import Any

from ssapling.core import load_named


def load_task(spec: str) -> Any:
    """The task `spec` names, as MODULE:NAME, made with no arguments.

    Raises:
        ValueError: `spec` isn't MODULE:NAME, the module can't be imported, or it has no NAME.
    """
    return load_named(spec, "task")()
