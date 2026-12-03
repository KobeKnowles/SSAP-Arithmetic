"""The model interface: what any model receives, reports, declares and keeps.

SSAPling's model contract covers most of it: the buffered methods (`perceive`, `advance`, `poll`)
on the simulated clock, `diagnostics()` kept in every record step, `learning_operations` with
`learn`, `signals`, `set_evaluating`, `export_state` and `restore_state`, and
`accepts_description`. This module adds what SSAPling leaves to downstream code:

- **The step report**, the form of `diagnostics()`: the decisions a model made for one environment
  step, in order, each one `advance` on the simulated clock. A decision is an act, a think or a
  wait, may have been forced by the decision limits, and carries a focus rectangle per tick,
  optionally the gate shares of its reads and the short-term memory cards it read, and on a think
  its thought. At most one act, and only last: a step cut off by a deadline has none. A report
  without decisions (the teacher's, or none) reads as one unforced act.
- **Channels**: the observation fields a model reads, which an environment must give.
- **Declarations**: operations, signals, training-view labels, channels, decision limits, and
  memory, `problem` (cleared at every episode) or `day` (kept until `reset_memory`).
- **`InterfaceModel`**: all of the above as one structural Protocol, for the agent to implement.

A focus rectangle is `[left, top, right, bottom]`, inclusive, in cells from the view's top left
(column, row): the vocabulary's cell numbering (`vocabulary.cell`).
"""

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from ssapling.models import Refusal

__all__ = [
    "KINDS",
    "MEMORIES",
    "Decision",
    "Declarations",
    "InterfaceModel",
    "Kind",
    "Limits",
    "Memory",
    "Rectangle",
    "check_channels",
    "declarations",
    "missing_channels",
    "read_report",
    "write_report",
]

Kind = Literal["act", "think", "wait"]
KINDS: tuple[Kind, ...] = ("act", "think", "wait")

Memory = Literal["problem", "day"]
"""How long a model's short-term memory lasts: one problem (cleared by `reset_episode`), or a day
(kept across problems until `reset_memory`)."""
MEMORIES: tuple[Memory, ...] = ("problem", "day")

Rectangle = tuple[int, int, int, int]
"""A focus rectangle: left, top, right, bottom, inclusive, in cells from the view's top left."""

_KEYS = ("kind", "forced", "focus", "thought", "gates", "stm_reads")
_TOLERANCE = 1e-6  # how far gate shares may sum from 1


@dataclass(frozen=True)
class Decision:
    """One decision of a step: one `advance` on the simulated clock.

    Attributes:
        kind: act (the step's output), think (a thought, no environment step) or wait.
        forced: The decision limits made it, not the model's choice.
        focus: One rectangle per tick.
        thought: A think's text (possibly empty); None for the other kinds.
        gates: Each input buffer's share of the decision's reads, or None if not reported.
        stm_reads: The short-term memory cards read, as (card, weight): the card's number in
            write order since the memory was last cleared, and its weight, 0 to 1.

    Raises:
        ValueError: A field breaks the form; the error names the rule.
    """

    kind: Kind
    forced: bool = False
    focus: tuple[Rectangle, ...] = ()
    thought: str | None = None
    gates: Mapping[str, float] | None = None
    stm_reads: tuple[tuple[int, float], ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind is one of {', '.join(KINDS)}; got {self.kind!r}")
        if not isinstance(self.forced, bool):
            raise ValueError(f"forced is true or false; got {self.forced!r}")
        for rectangle in self.focus:
            _check_rectangle(rectangle)
        if self.thought is not None and self.kind != "think":
            raise ValueError(f"only a think has a thought; this {self.kind} has {self.thought!r}")
        if self.thought is not None and not isinstance(self.thought, str):
            raise ValueError(f"a thought is text; got {self.thought!r}")
        if self.gates is not None:
            _check_gates(self.gates)
        for card, weight in self.stm_reads:
            if not _whole(card) or card < 0:
                raise ValueError(f"an STM read's card is a whole number, 0 or more; got {card!r}")
            if not _number(weight) or not 0 <= weight <= 1:
                raise ValueError(f"an STM read's weight is from 0 to 1; got {weight!r}")


def write_report(decisions: Sequence[Decision]) -> dict[str, Any]:
    """The step report of `decisions`, as the plain data `diagnostics()` returns: lists, dicts,
    text and numbers only, so SSAPling's codec stores it as it is.

    Raises:
        ValueError: An act that isn't the last decision.
    """
    _check_order([decision.kind for decision in decisions])
    report = []
    for decision in decisions:
        plain: dict[str, Any] = {"kind": decision.kind, "forced": decision.forced}
        if decision.focus:
            plain["focus"] = [list(rectangle) for rectangle in decision.focus]
        if decision.thought is not None:
            plain["thought"] = decision.thought
        if decision.gates is not None:
            plain["gates"] = dict(decision.gates)
        if decision.stm_reads:
            plain["stm_reads"] = [
                {"card": card, "weight": weight} for card, weight in decision.stm_reads
            ]
        report.append(plain)
    return {"decisions": report}


def read_report(report: Mapping[str, Any] | None) -> tuple[Decision, ...]:
    """The decisions of a step report, in order.

    No report, or one without `decisions`, is one unforced act: a model with no inner decisions
    (the teacher as a model). The report's other keys are the model's own and are ignored.

    Raises:
        ValueError: The report breaks the form; the error names the decision, from 0, and the rule.
    """
    if report is None or "decisions" not in report:
        return (Decision("act"),)
    given = report["decisions"]
    if not isinstance(given, list | tuple):
        raise ValueError(f"a report's decisions are a list; got {given!r}")
    decisions = []
    for index, plain in enumerate(given):
        try:
            decisions.append(_decision(plain))
        except (TypeError, ValueError) as error:
            raise ValueError(f"decision {index}: {error}") from None
    _check_order([decision.kind for decision in decisions])
    return tuple(decisions)


def missing_channels(channels: Iterable[str], description: Mapping[str, Any]) -> tuple[str, ...]:
    """The `channels` an environment's observation `description` doesn't give, in order. The
    description lists its fields under `fields`, as the workspace's does."""
    given = tuple(description.get("fields", ()))
    return tuple(channel for channel in channels if channel not in given)


def check_channels(model: object, description: Mapping[str, Any]) -> None:
    """Check that an environment's observation `description` gives every channel `model` reads.

    Raises:
        ValueError: A declared channel is missing; the error names every missing channel and the
            fields the environment gives.
    """
    missing = missing_channels(declarations(model).channels, description)
    if missing:
        given = ", ".join(description.get("fields", ())) or "none"
        raise ValueError(
            f"{type(model).__name__} reads channels the environment doesn't give: "
            f"{', '.join(missing)}; it gives {given}"
        )


@dataclass(frozen=True)
class Limits:
    """A model's decision limits, which force a decision when one would break them.

    Attributes:
        waits: The most waits in a row.
        thoughts: The most thoughts before an act.

    Raises:
        ValueError: A limit isn't a whole number, 0 or more.
    """

    waits: int
    thoughts: int

    def __post_init__(self) -> None:
        for name in ("waits", "thoughts"):
            value = getattr(self, name)
            if not _whole(value) or value < 0:
                raise ValueError(f"limits: {name} is a whole number, 0 or more; got {value!r}")


@dataclass(frozen=True)
class Declarations:
    """What a model declares besides its methods.

    Attributes:
        operations: Its learning operations (SSAPling's `learning_operations`).
        signals: The learning signals it uses (SSAPling's `signals`).
        labels: The training-view labels it learns from.
        channels: The observation fields it reads.
        limits: Its decision limits, or None for a model with no inner decisions.
        memory: How long its short-term memory lasts.
    """

    operations: frozenset[str]
    signals: frozenset[str]
    labels: tuple[str, ...]
    channels: tuple[str, ...]
    limits: Limits | None
    memory: Memory


def declarations(model: object) -> Declarations:
    """`model`'s declarations; what it leaves out is none (no operations, signals, labels or
    channels, no limits) and memory `problem`.

    Raises:
        TypeError: A collection of names is one string, or holds something else; limits aren't
            `Limits`. The error names the declaration.
        ValueError: Memory is neither `problem` nor `day`.
    """
    limits = getattr(model, "limits", None)
    if limits is not None and not isinstance(limits, Limits):
        raise TypeError(f"{type(model).__name__}.limits is Limits(waits, thoughts); got {limits!r}")
    memory = getattr(model, "memory", "problem")
    if memory not in MEMORIES:
        raise ValueError(
            f"{type(model).__name__}.memory is {' or '.join(MEMORIES)}; got {memory!r}"
        )
    return Declarations(
        operations=frozenset(_names(model, "learning_operations")),
        signals=frozenset(_names(model, "signals")),
        labels=_names(model, "labels"),
        channels=_names(model, "channels"),
        limits=limits,
        memory=memory,
    )


@runtime_checkable
class InterfaceModel(Protocol):
    """Everything a model implements to plug into the infrastructure.

    Every method may be `async def`, as SSAPling allows; `key` keeps lanes and participants apart.
    """

    @property
    def learning_operations(self) -> frozenset[str]: ...

    @property
    def signals(self) -> frozenset[str]: ...

    @property
    def labels(self) -> tuple[str, ...]: ...

    @property
    def channels(self) -> tuple[str, ...]: ...

    @property
    def limits(self) -> Limits | None: ...

    @property
    def memory(self) -> Memory: ...

    def perceive(self, observations: Any, *, key: Hashable | None = None) -> Any:
        """Put the observation in the input buffer."""

    def advance(self, *, key: Hashable | None = None) -> Any:
        """Make one decision."""

    def poll(self, *, key: Hashable | None = None) -> Any:
        """The output, once, or SSAPling's NOTHING."""

    def diagnostics(self, *, key: Hashable | None = None) -> Any:
        """The step report of the step just decided."""

    def reset_episode(self, *, key: Hashable | None = None) -> Any:
        """Begin an episode; under `memory: problem`, clear the memory too."""

    def reset_memory(self, *, key: Hashable | None = None) -> Any:
        """Clear the short-term memory."""

    def learn(self, operation: str, **payload: Any) -> Any:
        """Perform a learning operation; its statistics, by name."""

    def set_evaluating(self, evaluating: bool) -> Any:
        """Whether it is being evaluated, so learns nothing."""

    def export_state(self) -> Any:
        """Its whole state, buffers included, as plain data."""

    def restore_state(self, state: Any) -> Any:
        """Return to an exported state."""

    def accepts_description(self, kind: str, description: Any) -> bool | Refusal:
        """Whether it handles an environment's observations or actions: true, or false or a
        SSAPling `Refusal` saying why not."""


# Reading


def _decision(plain: Any) -> Decision:
    if not isinstance(plain, Mapping):
        raise ValueError(f"a decision is a mapping; got {plain!r}")
    unknown = sorted(set(plain) - set(_KEYS))
    if unknown:
        raise ValueError(f"unknown key {', '.join(unknown)}; a decision has {', '.join(_KEYS)}")
    if "kind" not in plain:
        raise ValueError("a decision has a kind")
    focus = plain.get("focus", [])
    reads = plain.get("stm_reads", [])
    if not isinstance(focus, list | tuple) or not isinstance(reads, list | tuple):
        raise ValueError("a decision's focus and stm_reads are lists")
    return Decision(
        kind=plain["kind"],
        forced=plain.get("forced", False),
        focus=tuple(_rectangle(rectangle) for rectangle in focus),
        thought=plain.get("thought"),
        gates=plain.get("gates"),
        stm_reads=tuple(_read(read) for read in reads),
    )


def _rectangle(plain: Any) -> Rectangle:
    if not isinstance(plain, list | tuple) or len(plain) != 4 or not all(map(_whole, plain)):
        raise ValueError(f"a focus rectangle is four whole numbers; got {plain!r}")
    left, top, right, bottom = plain
    return (left, top, right, bottom)


def _read(plain: Any) -> tuple[int, float]:
    if not isinstance(plain, Mapping) or set(plain) != {"card", "weight"}:
        raise ValueError(f"an STM read is {{card, weight}}; got {plain!r}")
    return (plain["card"], plain["weight"])


# Checking


def _check_order(kinds: Sequence[str]) -> None:
    for index, kind in enumerate(kinds[:-1]):
        if kind == "act":
            raise ValueError(f"decision {index}: an act is the step's last decision")


def _check_rectangle(rectangle: Any) -> None:
    if not isinstance(rectangle, tuple) or len(rectangle) != 4 or not all(map(_whole, rectangle)):
        raise ValueError(f"a focus rectangle is four whole numbers; got {rectangle!r}")
    left, top, right, bottom = rectangle
    if min(rectangle) < 0:
        raise ValueError(f"a focus rectangle is in cells from the view's top left; got {rectangle}")
    if left > right:
        raise ValueError(f"a focus rectangle's left is at most its right; got {list(rectangle)}")
    if top > bottom:
        raise ValueError(f"a focus rectangle's top is at most its bottom; got {list(rectangle)}")


def _check_gates(gates: Any) -> None:
    if not isinstance(gates, Mapping) or not all(isinstance(name, str) for name in gates):
        raise ValueError(f"gate shares are a mapping from buffer names; got {gates!r}")
    shares = list(gates.values())
    if not all(_number(share) and share >= 0 for share in shares):
        raise ValueError(f"gate shares are numbers, 0 or more; got {dict(gates)}")
    if not math.isclose(sum(shares), 1.0, abs_tol=_TOLERANCE):
        raise ValueError(f"gate shares sum to 1; got {dict(gates)}, summing to {sum(shares)}")


def _names(model: object, declaration: str) -> tuple[str, ...]:
    declared = getattr(model, declaration, None)
    if declared is None:
        return ()
    where = f"{type(model).__name__}.{declaration}"
    if isinstance(declared, str) or not isinstance(declared, Iterable):
        raise TypeError(f"{where} is a collection of names, not {declared!r}")
    names = tuple(declared)
    if not all(isinstance(name, str) for name in names):
        raise TypeError(f"{where} holds names only; got {names!r}")
    return names


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)
