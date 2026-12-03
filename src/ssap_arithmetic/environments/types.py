"""Small result types: a problem's layout, a frame of the workspace, and the whole state a goal
is judged on."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

Cell = tuple[int, int, int]
"""A written cell: (x, y, symbol)."""

Position = tuple[int, int]
"""A grid position, (x, y), relative to where the body starts the problem."""


@dataclass(frozen=True)
class Layout:
    """What a task lays out for one problem.

    Attributes:
        cells: The cells the initialiser writes.
        fields: Each named field's cells, in reading order.
        answer_fields: The fields handed to the answer reader at Submit.
    """

    cells: tuple[Cell, ...]
    fields: Mapping[str, tuple[Position, ...]]
    answer_fields: tuple[str, ...]


@dataclass(frozen=True)
class State:
    """The whole workspace after a step, as a task judged on it reads it.

    Attributes:
        fields: Every field of the layout, the answer fields or not: its contents as bytes, in
            reading order, EMPTY for an empty cell.
        cells: Every written cell, the student's own working included, sorted by x and then y.
        body: The body's position.
        arm: The arm's position.
    """

    fields: Mapping[str, bytes]
    cells: tuple[Cell, ...]
    body: Position
    arm: Position


@dataclass(frozen=True)
class Frame:
    """The workspace at one moment, as `WorkspaceEnvironment.render` and `records.frames` give it.

    Attributes:
        step: Steps taken: 0 after reset.
        cells: Every written cell, sorted.
        body: The body's position.
        arm: The arm's position.
        view: The view's left, bottom, right and top, in grid coordinates.
        utterance: What the student hears next, under U1; None under U0.
        changed: The cells the last step wrote or erased.
        budget: Steps used, and steps allowed: the step limit.
        observation: What the model receives.
    """

    step: int
    cells: tuple[Cell, ...]
    body: Position
    arm: Position
    view: tuple[int, int, int, int]
    utterance: str | None
    changed: tuple[Position, ...]
    budget: tuple[int, int]
    observation: Mapping[str, Any]
