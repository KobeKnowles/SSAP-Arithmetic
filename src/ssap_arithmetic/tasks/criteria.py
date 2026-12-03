"""Criteria and teacher agreement.

A **criterion** is a milestone, in the paper's word (a step's `checkpoint` in the teacher's
procedure tree): the cells one semantic step leaves, each (x, y, symbol), with EMPTY for a cell it
erases. A task's criteria are its procedure's milestones, in order, one per semantic step that
writes or erases (`criteria_from`).

**The paper's rule**: the milestone after each writing step requires everything the procedure
has written and kept so far, and agreement is the share of a problem's milestones that the
agent's workspace matches at some step. So after each step, every milestone whose required
contents are all present counts as matched, and m is the number matched so far. Several can
match at once when work is written early, and a matched milestone stays matched if its contents
later change. The required contents are cumulative ((a), below), so a later milestone still
needs every earlier surviving cell: order is enforced that far, and no further. An agent that
skips erased work (a carry or a mark written, then erased) loses exactly the milestones whose
states it never showed (`agreement`).

**One world's count**, the rule of `reached` and `staged`, which `check_partial` and the progress
rewards use: only the next unmatched milestone may match, and in each world the count rises to
the furthest milestone present. In detail:
- **(a) The required contents are cumulative.** At milestone j they are every cell milestones 1
  to j write or erase, each as the latest of them leaves it (`required`). Subtraction writes a
  leading zero and later erases it, and a borrow can lower a 9 written by an earlier borrow;
  otherwise a cell would have to hold two values at once.
- **(b) In order, as far as it goes.** Within one world, matching goes on to the next milestone
  while it holds. So work written early counts once the work before it is there.
- **(c) A later match counts the earlier ones.** If milestone j's required contents are present,
  milestones 1 to j all count as matched, including any whose cells a later one overwrote. So a
  world that is what the reference leaves after step j counts j, however it was reached, and the
  teacher's progress (teachers/teacher.py) follows the same rule.

Together, for `reached`: in each world, the count rises to the furthest j whose required contents
are all present, and never falls.

**A worked example** (agreement). C1 writes 2 at (0, 0); C2 writes 4 at (-1, 0).
- The worlds {}, then {(0, 0): '2'}, then both, match C1, then C2: agreement 2.
- 4 written first matches nothing (C2 needs C1's 2 too). Once 2 is written, C1 and C2 match in
  that same world.
- If C1's 2 is erased after it matched, C1 stays counted, but C2 can't match until the 2 is back.
- C3 erasing (0, 0) and writing 6: a world with 4 and 6 and (0, 0) empty matches C3, whether or
  not C2 ever matched.

Exact scoring never goes through criteria: agreement is a separate measurement.

**Named criteria**: each milestone with a name, its number from 1 and its innermost procedure
("1 add"), and tags, its events' names then the procedures it was called through, outermost
first, each once. The teacher's reward policies use them; their cells are exactly the criteria's.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ssap_arithmetic.environments import EMPTY

Position = tuple[int, int]

Criterion = tuple[tuple[int, int, int], ...]
"""One milestone's cells, each (x, y, symbol), EMPTY for an erased cell."""

World = Mapping[Position, int]
"""A workspace's written cells, {(x, y): symbol}; a cell not in it is empty."""


def required(criteria: Sequence[Criterion]) -> list[dict[Position, int]]:
    """The contents each milestone requires, cumulatively: at milestone j, every cell
    milestones 1..j write or erase, as the latest of them leaves it."""
    so_far: dict[Position, int] = {}
    each = []
    for criterion in criteria:
        for x, y, symbol in criterion:
            so_far[x, y] = symbol  # a later milestone's value replaces an earlier one's
        each.append(dict(so_far))
    return each


def agreement(criteria: Sequence[Criterion], worlds: Iterable[World]) -> int:
    """m: how many of the milestones a trajectory matches, by the paper's rule.

    `worlds` are the workspace after reset and after each step, in order. A milestone is matched
    if its cumulative required contents are all present in any of them; once matched it
    stays counted. (The reset's world matches none of the paper's procedures' milestones.)
    """
    matched: set[int] = set()
    for world in worlds:
        matched |= present(criteria, world)
    return len(matched)


def present(criteria: Sequence[Criterion], world: World) -> set[int]:
    """Every j whose required contents are all present in `world`, in the same one pass as
    `reached`."""
    need: dict[Position, int] = {}
    differ = 0
    found = set()
    for j, criterion in enumerate(criteria, start=1):
        for x, y, symbol in criterion:
            have = world.get((x, y), EMPTY)
            if (x, y) in need and have != need[x, y]:
                differ -= 1
            need[x, y] = symbol
            if have != symbol:
                differ += 1
        if differ == 0:
            found.add(j)
    return found


def staged(criteria: Sequence[Criterion], world: World) -> int:
    """How many milestones one world matches, by the same rule: the staged score of a single
    state, with no history."""
    return reached(criteria, world)


def reached(criteria: Sequence[Criterion], world: World) -> int:
    """The furthest j whose required contents are all present in `world`, or 0.

    One pass, keeping the required contents so far and how many of their cells the world differs
    in, so it costs what checking each milestone once does.
    """
    need: dict[Position, int] = {}
    differ = 0
    furthest = 0
    for j, criterion in enumerate(criteria, start=1):
        for x, y, symbol in criterion:
            have = world.get((x, y), EMPTY)
            if (x, y) in need and have != need[x, y]:
                differ -= 1
            need[x, y] = symbol
            if have != symbol:
                differ += 1
        if differ == 0:
            furthest = j
    return furthest


def criteria_from(tree: Any) -> list[Criterion]:
    """A procedure's criteria: the milestone of each semantic step that writes or erases, in
    order. `tree` is a `teachers.Tree`, which this area may not import: anything whose `steps`
    each have a `checkpoint` (its milestone) will do."""
    return [tuple(step.checkpoint) for step in tree.steps if step.checkpoint]


@dataclass(frozen=True)
class NamedCriterion:
    """A milestone with a name and tags.

    Attributes:
        name: Its milestone number, from 1 as `reached` counts, and its innermost procedure:
            "1 add".
        tags: Its events' names, then the procedures it was called through, outermost first,
            each once: ("carry", "addition", "add").
        cells: Its cells, exactly as `criteria_from` gives them.
    """

    name: str
    tags: tuple[str, ...]
    cells: Criterion


def named_criteria_from(tree: Any) -> list[NamedCriterion]:
    """A procedure's criteria, each named and tagged, in order. `tree` is duck-typed as for
    `criteria_from`: its steps each have a `checkpoint`, `calls` (each with a `name`, outermost
    first) and `events` (each a name and its details)."""
    named: list[NamedCriterion] = []
    for step in tree.steps:
        if step.checkpoint:
            tags = [name for name, _ in step.events] + [call.name for call in step.calls]
            named.append(
                NamedCriterion(
                    name=f"{len(named) + 1} {step.calls[-1].name}",
                    tags=tuple(dict.fromkeys(tags)),  # each once, in first-seen order
                    cells=tuple(step.checkpoint),
                )
            )
    return named
