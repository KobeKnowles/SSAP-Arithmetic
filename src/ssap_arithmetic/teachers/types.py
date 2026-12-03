"""The tree a procedure makes, as data.

```text
procedure              Python, written once per task
 └─ semantic step      one update of the work; its writes are its checkpoint
     └─ sub-goal       look at, go to and write, go to and erase, think (say), submit
         └─ step       one interaction step: an action, with an utterance or none
```

The tree holds the first three layers. Looks, moves and where each utterance goes depend on the
view and on where the body is, so they are worked out as the teacher acts. The tree also holds the
procedures each step was called through, and the placeholders still pending.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

Position = tuple[int, int]
"""A grid position, (x, y)."""


class Place(NamedTuple):
    """A cell a procedure names, with the layout field it was counted from, if any."""

    x: int
    y: int
    field: str | None = None


class Call(NamedTuple):
    """A procedure a semantic step was called through: its name, and the first line of its
    docstring ("" if it has none)."""

    name: str
    summary: str


@dataclass(frozen=True)
class Read:
    """A cell a semantic step (or the Submit) depends on, and how look utterances name it.

    `after` is where its look goes: None for a read made before the step began, looked at
    before the step's thought; else the number of the step's sub-goals before it, so it is
    looked at after the thought and those sub-goals.
    """

    cell: Position
    what: str
    after: int | None = None


@dataclass(frozen=True)
class Subgoal:
    """Something a semantic step does: write or erase a cell, point the arm at one, or think
    aloud.

    Attributes:
        kind: write, erase, point or think.
        cell: Where a write, erase or point goes.
        symbol: What a write puts there.
        field: The layout field the cell was counted from, which `goto` utterances name.
        say: Its sub-goal utterance; for a think, what it says; for a point, what it says once
            the arm is there.
    """

    kind: Literal["write", "erase", "think", "point"]
    cell: Position | None = None
    symbol: int | None = None
    field: str | None = None
    say: str | None = None


@dataclass(frozen=True)
class SemanticStep:
    """One update of the work.

    Attributes:
        index: Its place in the tree, from 0.
        plan: The plan utterance said before it, if any.
        say: Its semantic-step utterance.
        reads: The cells it depends on, in order.
        subgoals: What it does, in order.
        checkpoint: The cells it leaves, as (x, y, symbol) in the order first written, with
            EMPTY for an erased cell, each cell once: the step is done when the world holds
            these and the earlier steps' cells, each as the latest step leaves it.
        calls: The procedures it was called through, outermost first.
        events: The structural events it recorded (`p.event`), in order, each a name and its
            details: what the bundle's structural labels are made from.
        facts: The facts it declared (`p.fact`), in order, each a name and its value as text:
            what a probe may ask while the step is in progress.
    """

    index: int
    plan: str | None
    say: str | None
    reads: tuple[Read, ...]
    subgoals: tuple[Subgoal, ...]
    checkpoint: tuple[tuple[int, int, int], ...]
    calls: tuple[Call, ...] = ()
    events: tuple[tuple[str, Mapping[str, Any]], ...] = ()
    facts: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Pending:
    """A described placeholder, left by `p.todo` for someone to implement.

    Attributes:
        description: What it should do, such as "find the end of the number, moving right".
        at: The semantic step it is in, or the next one (`len(steps)`: the Submit).
        inside: Whether it is inside that semantic step.
        calls: The procedures it was called through, outermost first.
        where: The file and line of the `p.todo` call, such as "copy_number.py:58".
    """

    description: str
    at: int
    inside: bool
    calls: tuple[Call, ...]
    where: str


@dataclass(frozen=True)
class Tree:
    """A procedure's semantic steps for one problem, what its Submit depends on, and the
    placeholders still pending, in order."""

    steps: tuple[SemanticStep, ...]
    final_reads: tuple[Read, ...]
    pending: tuple[Pending, ...] = ()

    def facts(self, at: int | None) -> dict[str, str]:
        """The facts holding while semantic step `at` is in progress (None: once every step is
        done): each name's value as the latest step up to `at` declared it. A fact holds from
        the step that declares it until a later step declares it again."""
        holding: dict[str, str] = {}
        for step in self.steps if at is None else self.steps[: at + 1]:
            holding.update(step.facts)
        return holding
