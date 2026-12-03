"""The cell store: the world's contents.

The store is a canvas: a two-dimensional NumPy array of symbols covering the written area, filled
with EMPTY, with the grid position of its bottom-left corner. Any cell outside it reads as empty.
A write outside the array makes a new one, twice as large in each direction it must grow, and
copies the old one in. The array never shrinks: erasing writes EMPTY.

Array row r holds grid row y = bottom + r, and column c holds x = left + c, so y runs up the
array. A window reverses its rows, so they run from the top.
"""

import numbers

import numpy as np
from numpy.typing import NDArray

from .symbols import EMPTY

_FIRST_SIDE = 16  # the first canvas's width and height, centred on the first write


class CellStore:
    """The world's written cells, on an unbounded integer grid; every other cell is empty.

    Two stores are equal when they hold the same written cells, whatever their canvases' sizes.
    """

    def __init__(self) -> None:
        self._left = 0
        self._bottom = 0
        self._canvas: NDArray[np.uint8] = np.full((0, 0), EMPTY, dtype=np.uint8)

    def read(self, x: int, y: int) -> int:
        """The symbol at (x, y): EMPTY where nothing is written."""
        row, column = y - self._bottom, x - self._left
        height, width = self._canvas.shape
        if 0 <= row < height and 0 <= column < width:
            return int(self._canvas[row, column])
        return EMPTY

    def write(self, x: int, y: int, symbol: int) -> None:
        """Write an ASCII symbol (0-127) at (x, y), or EMPTY to erase it.

        Raises:
            ValueError: The symbol is PAD, or anything else outside 0-128. The store is unchanged.
        """
        whole = isinstance(symbol, numbers.Integral) and not isinstance(symbol, bool)
        if not (whole and 0 <= symbol <= EMPTY):
            raise ValueError(f"a cell's symbol is 0-127, or {EMPTY} to erase; got {symbol!r}")
        row, column = y - self._bottom, x - self._left
        height, width = self._canvas.shape
        if not (0 <= row < height and 0 <= column < width):
            if symbol == EMPTY:
                return  # outside the canvas every cell is already empty
            self._grow_to(x, y)
            row, column = y - self._bottom, x - self._left
        self._canvas[row, column] = symbol

    def erase(self, x: int, y: int) -> None:
        """Empty the cell at (x, y)."""
        self.write(x, y, EMPTY)

    def window(self, x: int, y: int, h_x: int, h_y: int) -> bytes:
        """The (2h_y+1) x (2h_x+1) cells centred on (x, y): rows from the top, each left to right.

        A copy: later writes leave it unchanged.
        """
        width, height = 2 * h_x + 1, 2 * h_y + 1
        left, bottom = x - h_x, y - h_y
        canvas_height, canvas_width = self._canvas.shape
        # Where the window lies on the canvas, and the part of it the canvas covers.
        row, column = bottom - self._bottom, left - self._left
        top_row, right_column = row + height, column + width
        if row >= 0 and column >= 0 and top_row <= canvas_height and right_column <= canvas_width:
            return self._canvas[row:top_row, column:right_column][::-1].tobytes()
        shown = np.full((height, width), EMPTY, dtype=np.uint8)
        low, high = max(row, 0), min(top_row, canvas_height)
        first, last = max(column, 0), min(right_column, canvas_width)
        if low < high and first < last:
            shown[low - row : high - row, first - column : last - column] = self._canvas[
                low:high, first:last
            ]
        return shown[::-1].tobytes()

    def cells(self) -> tuple[tuple[int, int, int], ...]:
        """Every written cell as (x, y, symbol), sorted by x and then y."""
        rows, columns = np.nonzero(self._canvas != EMPTY)
        xs = (columns + self._left).tolist()
        ys = (rows + self._bottom).tolist()
        symbols = self._canvas[rows, columns].tolist()
        return tuple(sorted(zip(xs, ys, symbols, strict=True)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CellStore):
            return NotImplemented
        return self.cells() == other.cells()

    def __repr__(self) -> str:
        return f"CellStore(cells={self.cells()!r})"

    def _grow_to(self, x: int, y: int) -> None:
        """Make a canvas, twice as large in each direction it must grow, that covers (x, y)."""
        height, width = self._canvas.shape
        if width == 0:
            self._left, self._bottom = x - _FIRST_SIDE // 2, y - _FIRST_SIDE // 2
            self._canvas = np.full((_FIRST_SIDE, _FIRST_SIDE), EMPTY, dtype=np.uint8)
            return
        left, bottom, new_width, new_height = self._left, self._bottom, width, height
        while x < left:
            left -= new_width
            new_width *= 2
        while x >= left + new_width:
            new_width *= 2
        while y < bottom:
            bottom -= new_height
            new_height *= 2
        while y >= bottom + new_height:
            new_height *= 2
        canvas = np.full((new_height, new_width), EMPTY, dtype=np.uint8)
        row, column = self._bottom - bottom, self._left - left
        canvas[row : row + height, column : column + width] = self._canvas
        self._left, self._bottom, self._canvas = left, bottom, canvas
