"""The motion compiler: reaching a target cell.

A target in view is reached with one MoveArm to its offset from the body. A target out of view is
first brought into view by moving the body toward it, one cell per step, diagonally while both
directions remain; the arm keeps its offset as the body moves. The body moves only for a target
out of view, so a wide problem is worked column by column (`working: local`).

The compiler never moves by absolute position: it moves until something is in view. Whether the
student could tell when to start and stop is for the observability check to judge.

`approach_keeping` is the same walk kept on the problem: where the compiler's walk would stand
the body on a cell with nothing of the problem in view, it reaches the same cell by the fewest
moves that keep the problem in view, turning as late as it must.
"""

from collections import deque
from collections.abc import Callable

from .types import Position

MOVES: tuple[Position, ...] = tuple(
    (dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)
)
"""The body's eight moves, in the order a tie between them goes."""


def approach(target: Position, body: Position, h_x: int, h_y: int) -> list[Position]:
    """The body's moves, each (dx, dy), that bring `target` into a view of radii (h_x, h_y)."""
    moves: list[Position] = []
    x, y = body
    while True:
        dx = _toward(target[0] - x, h_x)
        dy = _toward(target[1] - y, h_y)
        if (dx, dy) == (0, 0):
            return moves
        moves.append((dx, dy))
        x, y = x + dx, y + dy


def approach_keeping(
    target: Position, body: Position, h_x: int, h_y: int, keeps: Callable[[Position], bool]
) -> list[Position]:
    """`approach`'s moves, if every cell they stand the body on `keeps`. Otherwise the fewest
    moves to the same end whose every cell keeps, each the move nearest `approach`'s own toward
    that end (|dx - dx'| + |dy - dy'| least, ties in MOVES' order) among those that begin such a
    walk. `keeps` holds on finitely many cells.

    Raises:
        ValueError: No walk to the end keeps.
    """
    moves = approach(target, body, h_x, h_y)
    end, on = body, []
    for dx, dy in moves:
        end = (end[0] + dx, end[1] + dy)
        on.append(end)
    if all(keeps(cell) for cell in on):
        return moves
    left = {end: 0}  # each cell's fewest moves to the end, over cells that keep
    frontier = deque([end])
    while frontier and body not in left:
        cell = frontier.popleft()
        for dx, dy in MOVES:
            near = (cell[0] + dx, cell[1] + dy)
            if near not in left and (near == body or keeps(near)):
                left[near] = left[cell] + 1
                frontier.append(near)
    if body not in left:
        raise ValueError(f"no walk from {body} to {end} keeps the problem in view")
    walk: list[Position] = []
    here = body
    while here != end:
        own = approach(end, here, 0, 0)[0]
        dx, dy = min(
            (m for m in MOVES if left.get((here[0] + m[0], here[1] + m[1])) == left[here] - 1),
            key=lambda m: abs(m[0] - own[0]) + abs(m[1] - own[1]),
        )
        walk.append((dx, dy))
        here = (here[0] + dx, here[1] + dy)
    return walk


def _toward(distance: int, radius: int) -> int:
    """One step along an axis toward a target `distance` away, or none if it is within `radius`."""
    if abs(distance) <= radius:
        return 0
    return 1 if distance > 0 else -1
