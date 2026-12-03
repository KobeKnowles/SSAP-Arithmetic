"""Procedures: what a teacher teaches, written once per task.

A procedure is a Python function taking `p` and the layout's fields by name:

    def copy_number(p, number, copy):
        p.read(number.digit(-1), what="end")
        ...
        with p.step(say=f"copy {digit}"):
            p.write(copy.digit(i), digit)
        p.submit()

`run_procedure` runs it once on a problem's layout and returns its tree. Reads see the layout and
the procedure's own earlier writes, never the reference. A read declares that a semantic step
depends on the cell: the step it is in, or else the next one (the Submit, if none follows). A read
before a step is looked at before the step's thought; a read inside a step is looked at where it
is made, after the thought and the sub-goals before it.

`p.point(cell, say="7")` moves the arm to a cell without writing, so the arm marks what the words
refer to; they are said once the arm is there. It changes nothing in the world.

`p.todo("...")` leaves a described placeholder: the tree keeps it as pending, and the procedure
carries on. `p.event("carry", column=2)` records a structural event in the semantic step it is
in: a bundle's structural labels are made from them, and they change nothing the teacher does.
`p.fact("carry", 1)` records a fact of the procedure's state, as text, in the semantic step it is
in: it holds while that step is in progress, until a later step declares it again, and is what a
probe may ask (teachers/probes.py). It changes nothing the teacher does either.
"""

import contextlib
import inspect
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from ssap_arithmetic.environments import EMPTY, Layout

from .types import Call, Pending, Place, Position, Read, SemanticStep, Subgoal, Tree

Procedure = Callable[..., None]


class Field:
    """A layout field, by name, anchored at its last cell in reading order."""

    def __init__(self, name: str, cells: tuple[Position, ...]) -> None:
        self.name = name
        self.cells = cells

    def __len__(self) -> int:
        return len(self.cells)

    def digit(self, i: int) -> Place:
        """The cell i places left of the anchor, for any i: `digit(0)` is the ones digit,
        `digit(-1)` the cell after the field, and `digit(len(field))` the cell before it."""
        x, y = self.cells[-1]
        return Place(x - i, y, self.name)

    def shifted(self, k: int) -> "Field":
        """The field moved k cells left (right, for a negative k), with its name and length: its
        `digit(i)` is this field's `digit(i + k)`, for any i."""
        return Field(self.name, tuple((x - k, y) for x, y in self.cells))


class P:
    """What a procedure is written against. `run_procedure` makes one per run."""

    def __init__(self, layout: Layout, procedure: Procedure) -> None:
        self._world = {(x, y): symbol for x, y, symbol in layout.cells}
        self._calls = [_call(procedure)]  # the procedures running, innermost last
        self._steps: list[SemanticStep] = []
        self._pending: list[Pending] = []
        self._reads: list[Read] = []  # read since the last semantic step began
        self._plan: str | None = None
        self._open: _OpenStep | None = None
        self._final_reads: tuple[Read, ...] | None = None  # set by submit()

    def read(self, cell: Place | Position, what: str | None = None) -> str | None:
        """The cell's character, or None if it is empty.

        `what` names the cell in look utterances; it defaults to the field the cell was counted
        from.
        """
        self._require_running("reads")
        place = _place(cell)
        named = what or place.field or "cell"
        if self._open is not None:  # looked at here, after what the step has said and done
            self._open.reads.append(Read((place.x, place.y), named, len(self._open.subgoals)))
        else:
            self._reads.append(Read((place.x, place.y), named))
        symbol = self._world.get((place.x, place.y))
        return None if symbol is None else chr(symbol)

    def write(self, cell: Place | Position, value: str | int, say: str | None = None) -> None:
        """Go to the cell and write `value`: one character, or a digit 0-9."""
        step = self._require_step("writes")
        symbol = self._symbol(value, step)
        place = _place(cell)
        self._once(step, place)
        self._world[place.x, place.y] = symbol
        step.checkpoint[place.x, place.y] = symbol
        step.subgoals.append(Subgoal("write", (place.x, place.y), symbol, place.field, say))

    def erase(self, cell: Place | Position, say: str | None = None) -> None:
        """Go to the cell and erase it."""
        step = self._require_step("erases")
        place = _place(cell)
        self._once(step, place)
        self._world.pop((place.x, place.y), None)
        step.checkpoint[place.x, place.y] = EMPTY
        step.subgoals.append(Subgoal("erase", (place.x, place.y), None, place.field, say))

    def point(self, cell: Place | Position, say: str | None = None) -> None:
        """Move the arm to the cell without writing, so it marks what `say` refers to: the words
        are said once the arm is there. It writes nothing, so it adds nothing to the step's
        checkpoint, owns no cell and is never repaired."""
        step = self._require_step("points")
        place = _place(cell)
        step.subgoals.append(Subgoal("point", (place.x, place.y), None, place.field, say))

    def say(self, text: str) -> None:
        """Think aloud: an utterance with no action."""
        self._require_step("says something").subgoals.append(Subgoal("think", say=text))

    def plan(self, text: str) -> None:
        """A plan utterance, said before the next semantic step."""
        self._require_running("plans")
        if self._open is not None:
            raise ValueError(f"{self._where()}: plans inside a semantic step; plan before it")
        self._plan = text

    @contextlib.contextmanager
    def step(self, say: str | None = None) -> Iterator[None]:
        """A semantic step: its writes and erases form one checkpoint."""
        self._require_running("starts a semantic step")
        if self._open is not None:
            raise ValueError(f"{self._where()}: semantic steps don't nest")
        self._open = _OpenStep(len(self._steps), say, self._reads)
        self._reads = []
        yield
        step, self._open = self._open, None
        self._steps.append(
            SemanticStep(
                index=step.index,
                plan=self._plan,
                say=step.say,
                reads=tuple(step.reads),
                subgoals=tuple(step.subgoals),
                checkpoint=tuple((x, y, symbol) for (x, y), symbol in step.checkpoint.items()),
                calls=tuple(self._calls),
                events=tuple(step.events),
                facts=tuple(step.facts),
            )
        )
        self._plan = None

    def call(self, procedure: Procedure, **arguments: Any) -> None:
        """Run another procedure in place: its semantic steps join the tree in order."""
        self._calls.append(_call(procedure))
        try:
            procedure(self, **arguments)
        finally:
            self._calls.pop()

    def event(self, name: str, **details: Any) -> None:
        """Record a structural event, such as a carry, in this semantic step. It labels the
        problem (the bundle's structural families) and changes nothing the teacher does."""
        self._require_step("records an event").events.append((name, details))

    def fact(self, name: str, value: str | int) -> None:
        """Declare a fact of the procedure's state in this semantic step, such as the carry:
        what a probe may ask while the step is in progress, its value kept as text, as an answer
        is said. It changes nothing the teacher does."""
        self._require_step("declares a fact").facts.append((name, str(value)))

    def todo(self, description: str) -> None:
        """A placeholder: `description` says what should happen here, for someone to implement.
        The tree keeps it as pending, and the procedure carries on."""
        self._require_running("leaves a placeholder")
        here = inspect.currentframe()  # CPython keeps frames, so neither is None
        assert here is not None
        code = here.f_back
        assert code is not None
        self._pending.append(
            Pending(
                description=description,
                at=self._open.index if self._open is not None else len(self._steps),
                inside=self._open is not None,
                calls=tuple(self._calls),
                where=f"{Path(code.f_code.co_filename).name}:{code.f_lineno}",
            )
        )

    def submit(self) -> None:
        """Submit, ending the procedure."""
        self._require_running("submits")
        if self._open is not None:
            raise ValueError(f"{self._where()}: submits inside a semantic step")
        self._final_reads = tuple(self._reads)

    # Inside

    def _require_running(self, doing: str) -> None:
        if self._final_reads is not None:
            raise ValueError(f"{self._calls[-1].name}: {doing} after submitting")

    def _require_step(self, doing: str) -> "_OpenStep":
        self._require_running(doing)
        if self._open is None:
            raise ValueError(f"{self._where()}: {doing} outside a semantic step")
        return self._open

    def _where(self) -> str:
        name = self._calls[-1].name
        if self._open is not None:
            return f"{name}, semantic step {self._open.index}"
        if not self._steps:
            return f"{name}, before any semantic step"
        return f"{name}, after semantic step {len(self._steps) - 1}"

    def _once(self, step: "_OpenStep", place: "Place") -> None:
        """A semantic step writes or erases each cell once: its checkpoint keeps only what it
        leaves, so an earlier value could never be checked, repaired or matched."""
        if (place.x, place.y) in step.checkpoint:
            raise ValueError(
                f"{self._where()}: changes {(place.x, place.y)} a second time; a semantic step "
                "writes or erases each cell once, so split it into two steps"
            )

    def _symbol(self, value: str | int, step: "_OpenStep") -> int:
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 9:
            return ord(str(value))
        if isinstance(value, str) and len(value) == 1 and ord(value) < EMPTY:
            return ord(value)
        raise ValueError(
            f"{self._calls[-1].name}, semantic step {step.index}: writes {value!r}, not an ASCII "
            "character or a digit 0-9"
        )


class _OpenStep:
    """A semantic step being written."""

    def __init__(self, index: int, say: str | None, reads: list[Read]) -> None:
        self.index = index
        self.say = say
        self.reads = reads
        self.subgoals: list[Subgoal] = []
        self.checkpoint: dict[Position, int] = {}
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.facts: list[tuple[str, str]] = []


def run_procedure(procedure: Procedure, layout: Layout) -> Tree:
    """Run `procedure` on `layout`, the problem's layout, and return its tree.

    Raises:
        ValueError: The procedure writes something other than ASCII, writes, erases or says
            something outside a semantic step, nests semantic steps, or never submits. The
            error names the procedure and where it was.
    """
    p = P(layout, procedure)
    fields = {field: Field(field, tuple(cells)) for field, cells in layout.fields.items()}
    procedure(p, **fields)
    if p._final_reads is None:
        raise ValueError(f"{p._calls[0].name}: ends without submitting (p.submit())")
    return Tree(steps=tuple(p._steps), final_reads=p._final_reads, pending=tuple(p._pending))


def _place(cell: Place | Position) -> Place:
    return cell if isinstance(cell, Place) else Place(cell[0], cell[1])


def _call(procedure: Procedure) -> Call:
    """The procedure's name, and the first line of its own docstring ("" without one)."""
    doc = (getattr(procedure, "__doc__", None) or "").strip()
    return Call(getattr(procedure, "__name__", repr(procedure)), doc.splitlines()[0] if doc else "")
