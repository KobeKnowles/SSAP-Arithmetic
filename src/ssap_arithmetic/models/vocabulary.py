"""The vocabulary: token ids, and the codecs between the workspace's terms and a model's.

**Tokens.** 0-127 are the ASCII characters, so a cell's symbol and an utterance's character are
their own tokens. 128 is an empty cell and 129 PAD, as the workspace's symbols. 130-134 are the
markers of a step's layout (models/torch/layout.py): OBS before the view, UTT before the
utterance heard, BOS before the utterance said, EOS after it, and ACT before the action. 135-255
are reserved, so every token fits in a byte.

**Utterances.** An utterance's target is its characters then EOS, so a silent step's is EOS
alone; generated tokens read back as text up to the first EOS.

**Actions.** A workspace action's target is what the action module's heads predict: its type (an
index into ACTION_TYPES, the paper's order) and, for the types that take one, its argument. A
body move is one of the eight DIRECTIONS (N, NE, E, SE, S, SW, W, NW, clockwise from up); the
arm's target is a visible cell, numbered row-major from the view's top left; a write is its
symbol. Any utterance the action carries is the utterance target's business, not the action's.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ssap_arithmetic.environments import EMPTY, PAD

__all__ = [
    "ACT",
    "ACTION_TYPES",
    "BOS",
    "DIRECTIONS",
    "EMPTY",
    "EOS",
    "OBS",
    "PAD",
    "SIZE",
    "UTT",
    "ActionTarget",
    "action_target",
    "cell",
    "utterance_target",
    "utterance_text",
    "utterance_tokens",
    "workspace_action",
]

OBS, UTT, BOS, EOS, ACT = 130, 131, 132, 133, 134
SIZE = 256
"""Every token is below SIZE; 135 and up are reserved for later special tokens."""

ACTION_TYPES = ("move_body", "move_arm", "write", "erase", "submit", "noop")
"""The action types, in the paper's order: a target's `type` indexes this."""

DIRECTIONS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
"""A body move's (dx, dy) for each direction: N, NE, E, SE, S, SW, W, NW."""

ASCII = 128


@dataclass(frozen=True)
class ActionTarget:
    """What the heads predict for one action: its type, an index into ACTION_TYPES, and the
    argument its head predicts (a direction, a visible cell or a symbol), or None."""

    type: int
    argument: int | None


def utterance_tokens(text: str) -> tuple[int, ...]:
    """The tokens of `text`: its characters' code points.

    Raises:
        ValueError: A character isn't ASCII; the error names it.
    """
    for character in text:
        if ord(character) >= ASCII:
            raise ValueError(f"an utterance is ASCII text; {character!r} isn't")
    return tuple(map(ord, text))


def utterance_target(text: str) -> tuple[int, ...]:
    """The tokens a model learns to say for `text`: its characters, then EOS.

    Raises:
        ValueError: As `utterance_tokens`.
    """
    return (*utterance_tokens(text), EOS)


def utterance_text(tokens: Sequence[int]) -> str:
    """The text of generated `tokens`, up to the first EOS, or all of them if there is none.

    Raises:
        ValueError: A token before the first EOS is neither ASCII nor EOS; the error names it.
    """
    text = []
    for token in tokens:
        if token == EOS:
            break
        if not 0 <= token < ASCII:
            raise ValueError(f"token {token} isn't an ASCII character or EOS, so it can't be said")
        text.append(chr(token))
    return "".join(text)


def cell(dx: int, dy: int, view: tuple[int, int]) -> int:
    """The number of the visible cell at offset (dx, dy) from the body, on a view of radii `view`
    (h_x, h_y): row-major from the view's top left, as the arm's target and channel number it."""
    h_x, h_y = view
    return (h_y - dy) * (2 * h_x + 1) + (dx + h_x)


def action_target(action: Mapping[str, Any], view: tuple[int, int]) -> ActionTarget:
    """The heads' target for the workspace `action`, on a view of radii `view` (h_x, h_y).

    Raises:
        ValueError: No head can predict the action (an unknown type, a body move that isn't to a
            neighbour, the arm outside the view, a symbol that isn't ASCII); the error names it.
    """
    kind = action.get("type")
    if kind not in ACTION_TYPES:
        raise ValueError(f"no head can predict {action!r}: its type isn't one of {ACTION_TYPES}")
    index = ACTION_TYPES.index(kind)
    if kind == "move_body":
        move = (action.get("dx"), action.get("dy"))
        if move not in DIRECTIONS:
            raise ValueError(f"no head can predict {action!r}: a body moves to a neighbour")
        return ActionTarget(index, DIRECTIONS.index(move))
    if kind == "move_arm":
        h_x, h_y = view
        dx, dy = action.get("dx"), action.get("dy")
        if not (isinstance(dx, int) and isinstance(dy, int) and abs(dx) <= h_x and abs(dy) <= h_y):
            raise ValueError(f"no head can predict {action!r}: the arm must stay in the view")
        return ActionTarget(index, cell(dx, dy, view))
    if kind == "write":
        symbol = action.get("symbol")
        if not (isinstance(symbol, int) and 0 <= symbol < ASCII):
            raise ValueError(f"no head can predict {action!r}: a write is an ASCII symbol")
        return ActionTarget(index, symbol)
    return ActionTarget(index, None)


def workspace_action(target: ActionTarget, view: tuple[int, int]) -> dict[str, Any]:
    """The workspace action the heads' `target` stands for, on a view of radii `view`: the
    inverse of `action_target`, with no utterance."""
    kind = ACTION_TYPES[target.type]
    argument = target.argument
    if kind == "move_body":
        assert argument is not None
        dx, dy = DIRECTIONS[argument]
        return {"type": kind, "dx": dx, "dy": dy}
    if kind == "move_arm":
        assert argument is not None
        h_x, h_y = view
        row, column = divmod(argument, 2 * h_x + 1)
        return {"type": kind, "dx": column - h_x, "dy": h_y - row}
    if kind == "write":
        return {"type": kind, "symbol": argument}
    return {"type": kind}
