"""The knowledge model: what the teacher may know at a moment.

A teacher that knows more than the student shows behaviour the student can't copy. Two models, each
the same under U0 and U1, chosen by the teacher's `knowledge` setting:
- `fixed` (the paper's teacher): the teacher knows a cell when it is in the current view, or the
  teacher read it earlier in the same semantic step;
- `focus` (a large view with a covert focus): the teacher knows a cell when it is inside the focus
  it held when it began working out the step, or it read it earlier in the same semantic step.

Nothing read carries over from one semantic step to the next: the teacher makes a new model for
each. A read of a cell it doesn't know becomes a look (teachers/teacher.py).

A focus is a rectangle in the view, `(left, top, right, bottom)` in view cells: columns from the
view's left edge and rows from its top, both inclusive. It is the vocabulary's numbering of the
visible cells (models/vocabulary.py, `cell`), so the teacher's focus label and a model's own focus
use one form.
"""

from .types import Position

Rect = tuple[int, int, int, int]
"""A focus: (left, top, right, bottom) in view cells, both inclusive."""


def view_cell(cell: Position, body: Position, h_x: int, h_y: int) -> Position:
    """The (column, row) of `cell` in the view of a body at `body`, of radii (h_x, h_y): columns
    from the left, rows from the top. A cell out of view gets a column or row outside the view."""
    return cell[0] - body[0] + h_x, h_y - (cell[1] - body[1])


class FixedKnowledge:
    """What the teacher knows within one semantic step, for a view of radii (h_x, h_y)."""

    def __init__(self, h_x: int, h_y: int) -> None:
        self.h_x = h_x
        self.h_y = h_y
        self._read: set[Position] = set()

    def in_view(self, cell: Position, body: Position) -> bool:
        """Whether `cell` is in the view of a body at `body`."""
        return abs(cell[0] - body[0]) <= self.h_x and abs(cell[1] - body[1]) <= self.h_y

    def knows(self, cell: Position, body: Position) -> bool:
        """Whether the teacher, with its body at `body`, knows what `cell` holds."""
        return self.in_view(cell, body) or cell in self._read

    def remember(self, cell: Position) -> None:
        """The teacher has read `cell`: it knows it for the rest of the semantic step."""
        self._read.add(cell)

    def remembers(self, cell: Position) -> bool:
        """Whether the teacher read `cell` earlier in the semantic step."""
        return cell in self._read


class FocusKnowledge(FixedKnowledge):
    """What the teacher knows within one semantic step under `focus`: the cells inside `held`,
    the focus it held when it began working out the step, and what it reads."""

    def __init__(self, h_x: int, h_y: int, held: Rect) -> None:
        super().__init__(h_x, h_y)
        self.held = held

    def knows(self, cell: Position, body: Position) -> bool:
        """Whether the teacher, with its body at `body`, knows what `cell` holds: inside the held
        focus, which stays put in the view as the body moves, or read earlier in the step."""
        left, top, right, bottom = self.held
        column, row = view_cell(cell, body, self.h_x, self.h_y)
        return (left <= column <= right and top <= row <= bottom) or self.remembers(cell)
