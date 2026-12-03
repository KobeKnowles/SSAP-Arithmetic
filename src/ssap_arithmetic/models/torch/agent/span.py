"""How many steps the short-term memory's entries span, for the table of model costs
(study/model_costs.py).

The memory adds an entry for the view when its cells or arm position change, and at a problem's
first step, and one for the heard utterance when it isn't empty; it keeps the last S. So under
utterances, or under a smaller view, which moves more, the same S entries reach back fewer steps.

    added = entered(training_items(record))   # [1, 1, 2, 0, ...]: entries each step adds
    spans(added, size=16)                     # [None, ..., 9, 9, 10]

Both are plain Python over one demonstration's training items: no model is run. `entered`
counts as the model does (`network.Prepared.entered`).
"""

from collections.abc import Sequence
from typing import Any

__all__ = ["entered", "spans"]


def entered(items: Sequence[Any]) -> list[int]:
    """The entries each step of one demonstration adds: its `items` are the demonstration's
    training items, in order, from its first step."""
    added = []
    before: tuple[Any, Any] | None = None
    for item in items:
        view = (item.observation["cells"], item.observation["arm"])
        added.append(int(view != before) + int(bool(item.heard)))
        before = view
    return added


def spans(added: Sequence[int], *, size: int) -> list[int | None]:
    """Each step's span: the steps from the one that added the oldest of the newest
    `size` entries to this one, both counted; None while fewer than `size` have been added."""
    steps: list[int] = []  # the step that added each entry, in order
    found: list[int | None] = []
    for step, count in enumerate(added):
        steps += [step] * count
        found.append(step - steps[-size] + 1 if len(steps) >= size else None)
    return found
